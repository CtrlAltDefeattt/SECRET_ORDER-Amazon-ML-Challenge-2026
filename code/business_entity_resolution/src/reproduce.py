"""Regenerate the submitted v6 TSVs with the packaged fitted models.

The supplied training data were used to fit the included model files. This
entry point performs deterministic full-test inference and exact completion.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from candidates import DiskCandidateIndex
from features import build_features
from features_v2 import add_features as add_text_features
from features_v3 import add_features as add_address_features
from features_context import add_features as add_context_features
from streaming_io import UniqueTargetSink, list_writer, source_chunks, write_candidate_chunk


EXPECTED_BASE_SHA256 = "016245ebe6421a8c3c7fcb9ea57e49462eb8fce9f3936c7ac010de2d6157712d"
EXPECTED_FINAL_SHA256 = "ae5f51cf8ddc35a66688e29704458e894a46f3d5d07f83029a313b42eb65514f"
EXPECTED_CANDIDATE_SHA256 = "5a6caa16809efc32b95cf9946d4782b1f7d3867e678a0dfe322a38e57ee8c8f9"
THRESHOLDS = {"US": 0.68, "India": 0.70, "France": 0.70}
HEADER = ["source1_entity_id", "candidate_entity_ids"]


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dataset_root(path: Path) -> Path:
    for candidate in (path, path / "dataset"):
        if (candidate / "test" / "test_source1.tsv").is_file() and (
            candidate / "test" / "test_source2.tsv"
        ).is_file() and (candidate / "test" / "test_source3.tsv").is_file():
            return candidate
    raise FileNotFoundError("Expected test/test_source{1,2,3}.tsv under --data or --data/dataset")


def infer(data: Path, scratch: Path, models_dir: Path, source_chunk: int,
          index_dir: Path | None = None, limit: int | None = None) -> dict:
    test_dir = data / "test"
    index_dir = index_dir or scratch / "target_index"
    baseline_dir = scratch / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    models = {
        "US": lgb.Booster(model_file=str(models_dir / "base" / "model_US.txt")),
        "France": lgb.Booster(model_file=str(models_dir / "base" / "model_generic.txt")),
        "India": lgb.Booster(model_file=str(models_dir / "context" / "model_India.txt")),
    }
    index = DiskCandidateIndex(
        [test_dir / "test_source2.tsv", test_dir / "test_source3.tsv"], index_dir
    )
    handle, writer = list_writer(baseline_dir / "candidate_pairs.tsv", HEADER)
    sink = UniqueTargetSink(scratch / "best_predictions.sqlite")
    rows = pairs_count = 0
    started = time.monotonic()
    try:
        for chunk_number, reference in enumerate(
            source_chunks(test_dir / "test_source1.tsv", source_chunk), start=1
        ):
            if limit is not None and rows >= limit:
                break
            if limit is not None and rows + len(reference) > limit:
                reference = reference.iloc[: limit - rows].reset_index(drop=True)
            all_pairs = []
            all_probabilities = []
            all_thresholds = []
            for country in reference.country.drop_duplicates():
                if country not in models:
                    raise ValueError(f"Unexpected country {country!r}")
                country_reference = reference.loc[reference.country.eq(country)].reset_index(drop=True)
                pairs, targets = index.query(
                    country_reference,
                    max_candidates=160 if country == "India" else 40,
                    expanded_query=country == "India",
                )
                all_pairs.append(pairs)
                if len(pairs):
                    features = add_address_features(
                        country_reference, targets, pairs,
                        add_text_features(
                            country_reference, targets, pairs,
                            build_features(country_reference, targets, pairs),
                        ),
                    )
                    if country == "India":
                        features = add_context_features(targets, pairs, features)
                    expected = models[country].feature_name()
                    if list(features.columns) != expected:
                        raise ValueError(f"Feature order differs from fitted {country} model")
                    probabilities = models[country].predict(features, num_threads=3).astype(np.float32)
                else:
                    probabilities = np.empty(0, dtype=np.float32)
                all_probabilities.append(probabilities)
                all_thresholds.append(np.full(len(pairs), THRESHOLDS[country], dtype=np.float32))
            pairs = pd.concat(all_pairs, ignore_index=True)
            probabilities = np.concatenate(all_probabilities)
            thresholds = np.concatenate(all_thresholds)
            write_candidate_chunk(writer, reference, pairs)
            sink.add(reference, pairs, probabilities, thresholds)
            rows += len(reference)
            pairs_count += len(pairs)
            if chunk_number % 100 == 0:
                handle.flush()
                print(f"Inference: {rows:,} sources, {pairs_count:,} candidate pairs, "
                      f"{(time.monotonic()-started)/60:.1f} min", flush=True)
            del reference, all_pairs, all_probabilities, all_thresholds, pairs, probabilities, thresholds
            gc.collect()
        handle.close()
        links = sink.write_matches(baseline_dir / "matching_results.tsv")
        return {"rows": rows, "pairs": pairs_count, "links": links,
                "baseline_dir": str(baseline_dir), "index_dir": str(index_dir)}
    finally:
        if not handle.closed:
            handle.close()
        sink.close()
        index.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Extracted student_resource or dataset directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory to receive both final TSVs")
    parser.add_argument("--scratch", type=Path, required=True, help="Large writable temporary directory")
    parser.add_argument("--source-chunk", type=int, default=250)
    parser.add_argument("--index-dir", type=Path, help="Reuse a previously built target index")
    parser.add_argument("--limit", type=int, help="Smoke test first N sources; no final completion")
    args = parser.parse_args()
    if args.source_chunk < 1 or args.limit is not None and args.limit < 1:
        parser.error("--source-chunk and --limit must be positive")
    data = dataset_root(args.data.resolve())
    scratch = args.scratch.resolve()
    output = args.output.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    models_dir = Path(__file__).resolve().parents[1] / "models"
    report = infer(data, scratch, models_dir, args.source_chunk,
                   args.index_dir.resolve() if args.index_dir else None, args.limit)
    baseline = Path(report["baseline_dir"])
    if args.limit is not None:
        print(json.dumps({**report, "mode": "smoke test only"}, indent=2))
        return
    baseline_hash = digest(baseline / "matching_results.tsv")
    if baseline_hash != EXPECTED_BASE_SHA256:
        raise RuntimeError(
            "The inferred pre-completion file differs from the submitted baseline. "
            f"Expected {EXPECTED_BASE_SHA256}; got {baseline_hash}. "
            "Check input and dependency versions; do not treat this run as an exact reproduction."
        )
    bridge_dir = scratch / "bridge"
    cmd = [sys.executable, str(Path(__file__).with_name("target_bridge.py")),
           "--index-dir", report["index_dir"], "--cache-dir", str(scratch / "bridge_index"),
           "--baseline", str(baseline / "matching_results.tsv"),
           "--output-dir", str(bridge_dir), "--seed-threshold", "0"]
    subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name("union_bridge_candidates.py")),
                    "--baseline-candidates", str(baseline / "candidate_pairs.tsv"),
                    "--bridge-pairs", str(bridge_dir / "bridge_candidates.tsv"),
                    "--output", str(output / "candidate_pairs.tsv")], check=True)
    (bridge_dir / "matching_results.tsv").replace(output / "matching_results.tsv")
    actual = {name: digest(output / name) for name in ("matching_results.tsv", "candidate_pairs.tsv")}
    expected = {"matching_results.tsv": EXPECTED_FINAL_SHA256,
                "candidate_pairs.tsv": EXPECTED_CANDIDATE_SHA256}
    if actual != expected:
        raise RuntimeError(f"Final artifact hashes differ. Expected {expected}; got {actual}")
    (output / "reproduction_report.json").write_text(json.dumps({**report, "hashes": actual}, indent=2))
    print(json.dumps({**report, "hashes": actual}, indent=2), flush=True)


if __name__ == "__main__":
    main()

