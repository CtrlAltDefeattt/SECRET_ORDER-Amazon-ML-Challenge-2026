"""Disk-backed, bounded-memory challenge training and test inference."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from candidates import DiskCandidateIndex
from features import build_features
from io_utils import find_dataset_root
from learner import train_model
from metrics import candidate_recall
from streaming_io import (
    UniqueTargetSink,
    list_writer,
    sample_reference,
    sampled_truth,
    source_chunks,
    write_candidate_chunk,
    write_match_chunk,
)


def _paths(dataset_root: Path, split: str) -> tuple[Path, list[Path]]:
    folder = dataset_root / split
    return (
        folder / f"{split}_source1.tsv",
        [folder / f"{split}_source2.tsv", folder / f"{split}_source3.tsv"],
    )


def run(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    resource_dir = Path(args.resource_dir).expanduser().resolve()
    dataset_root = find_dataset_root(resource_dir)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    train_s1_path, train_target_paths = _paths(dataset_root, "train")
    test_s1_path, test_target_paths = _paths(dataset_root, "test")

    print("Sampling labeled Source 1 entities...", flush=True)
    train_reference = sample_reference(train_s1_path, args.training_entities)
    truth = sampled_truth(
        dataset_root / "train" / "train_ground_truth.tsv",
        set(train_reference["entity_id"]),
    )
    print(
        f"Training sample: {len(train_reference):,} entities, "
        f"{sum(map(len, truth.values())):,} true links", flush=True
    )

    print("Building/opening training target index...", flush=True)
    train_index = DiskCandidateIndex(
        target_paths=train_target_paths,
        index_dir=work_dir / "train_index",
        rebuild=args.rebuild_indexes,
    )
    candidate_parts = []
    feature_parts = []
    for start in range(0, len(train_reference), args.training_chunk):
        subset = train_reference.iloc[start : start + args.training_chunk].reset_index(drop=True)
        pairs, target_subset = train_index.query(subset, max_candidates=args.max_candidates)
        candidate_parts.append(pairs)
        feature_parts.append(build_features(subset, target_subset, pairs))
        if (start // args.training_chunk + 1) % 5 == 0:
            print(f"Training retrieval: {start + len(subset):,}/{len(train_reference):,}", flush=True)
        del subset, pairs, target_subset
        gc.collect()
    candidates = pd.concat(candidate_parts, ignore_index=True)
    features = pd.concat(feature_parts, ignore_index=True)
    train_index.close()
    del candidate_parts, feature_parts, train_index
    gc.collect()

    blocking_recall = candidate_recall(candidates, truth)
    print(
        f"Blocking sample: {len(candidates):,} candidates, "
        f"true-link recall {blocking_recall:.4f}", flush=True
    )
    model, threshold, report = train_model(train_reference, candidates, features, truth)
    report["training_blocking_recall"] = blocking_recall
    report["sampled_train_entities"] = len(train_reference)
    report["sampled_train_true_pairs"] = sum(map(len, truth.values()))
    report["max_candidates_per_entity"] = args.max_candidates
    report["training_chunk"] = args.training_chunk
    report["test_chunk"] = args.test_chunk
    print(
        f"Validation macro F0.5={report['validation_macro_f05']:.5f}, "
        f"threshold={threshold:.4f}, "
        f"unique_targets={report['enforce_unique_target_assignment']}",
        flush=True,
    )
    model.save_model(str(output_dir.parent / "business_matcher.ubj"))
    del candidates, features, train_reference, truth
    gc.collect()

    print("Building/opening test target index...", flush=True)
    test_index = DiskCandidateIndex(
        target_paths=test_target_paths,
        index_dir=work_dir / "test_index",
        rebuild=args.rebuild_indexes,
    )
    candidate_path = output_dir / "candidate_pairs.tsv"
    matching_path = output_dir / "matching_results.tsv"
    candidate_handle, candidate_writer = list_writer(
        candidate_path, ["source1_entity_id", "candidate_entity_ids"]
    )
    unique_targets = bool(report["enforce_unique_target_assignment"])
    if unique_targets:
        sink = UniqueTargetSink(work_dir / "best_predictions.sqlite")
        match_handle = None
        match_writer = None
    else:
        sink = None
        match_handle, match_writer = list_writer(
            matching_path, ["source1_entity_id", "matched_entity_ids"]
        )
    total_entities = total_candidates = total_raw_predictions = 0
    try:
        for chunk_number, reference_chunk in enumerate(
            source_chunks(test_s1_path, args.test_chunk), start=1
        ):
            pairs, target_subset = test_index.query(
                reference_chunk, max_candidates=args.max_candidates
            )
            pair_features = build_features(reference_chunk, target_subset, pairs)
            probabilities = (
                model.predict_proba(pair_features)[:, 1]
                if len(pair_features)
                else np.empty(0, dtype=np.float32)
            )
            write_candidate_chunk(candidate_writer, reference_chunk, pairs)
            if sink is not None:
                sink.add(reference_chunk, pairs, probabilities, threshold)
                total_raw_predictions += int((probabilities >= threshold).sum())
            else:
                total_raw_predictions += write_match_chunk(
                    match_writer, reference_chunk, pairs, probabilities, threshold
                )
            total_entities += len(reference_chunk)
            total_candidates += len(pairs)
            if chunk_number % args.progress_every == 0:
                candidate_handle.flush()
                if match_handle is not None:
                    match_handle.flush()
                print(
                    f"Test: {total_entities:,} entities, {total_candidates:,} "
                    f"candidates, {total_raw_predictions:,} raw predictions, "
                    f"{(time.monotonic()-started)/60:.1f} min",
                    flush=True,
                )
            del reference_chunk, pairs, target_subset, pair_features, probabilities
            gc.collect()
    finally:
        candidate_handle.close()
        if match_handle is not None:
            match_handle.close()

    if sink is not None:
        final_predicted_pairs = sink.write_matches(matching_path)
        sink.close()
    else:
        final_predicted_pairs = total_raw_predictions
    test_index.close()
    report["test_entities"] = total_entities
    report["test_candidate_pairs"] = total_candidates
    report["test_raw_predicted_pairs"] = total_raw_predictions
    report["test_final_predicted_pairs"] = final_predicted_pairs
    report["elapsed_seconds"] = round(time.monotonic() - started, 1)
    (output_dir.parent / "training_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Finished: {matching_path}\nCandidates: {candidate_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--training-entities", type=int, default=10_000)
    parser.add_argument("--training-chunk", type=int, default=750)
    parser.add_argument("--test-chunk", type=int, default=1_500)
    parser.add_argument("--max-candidates", type=int, default=40)
    parser.add_argument("--progress-every", type=int, default=40)
    parser.add_argument("--rebuild-indexes", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

