"""Train, validate, and infer an Amazon ML Challenge 2026 ER submission."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from candidates import generate_candidates
from features import build_features
from io_utils import find_dataset_root, read_sources, read_truth, validate_outputs, write_outputs
from learner import train_model
from metrics import candidate_recall


def _log(stage: str, start: float):
    print(f"{stage}: {time.monotonic() - start:.1f}s", flush=True)


def run(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    resource_dir = Path(args.resource_dir).expanduser().resolve()
    dataset_root = find_dataset_root(resource_dir)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_reference, train_target = read_sources(dataset_root, "train")
    test_reference, test_target = read_sources(dataset_root, "test")
    truth = read_truth(dataset_root)
    if set(train_reference["entity_id"]) != set(truth):
        raise ValueError("Ground truth must contain one row for every training Source 1 ID")
    _log("Read challenge data", started)

    params = dict(
        topk_name=args.topk_name,
        topk_address=args.topk_address,
        topk_combined=args.topk_combined,
        max_candidates=args.max_candidates,
    )
    train_candidates = generate_candidates(train_reference, train_target, **params)
    ceiling = candidate_recall(train_candidates, truth)
    print(
        f"Train blocking: {len(train_candidates):,} pairs, "
        f"positive-pair recall ceiling {ceiling:.4f}",
        flush=True,
    )
    train_features = build_features(train_reference, train_target, train_candidates)
    _log("Generated training candidates and features", started)

    model, threshold, report = train_model(
        train_reference, train_candidates, train_features, truth
    )
    report["training_blocking_recall"] = ceiling
    report["train_source1_records"] = len(train_reference)
    report["train_target_records"] = len(train_target)
    report["test_source1_records"] = len(test_reference)
    report["test_target_records"] = len(test_target)
    report["candidate_settings"] = params
    _log("Trained and validated XGBoost matcher", started)

    test_candidates = generate_candidates(test_reference, test_target, **params)
    test_features = build_features(test_reference, test_target, test_candidates)
    probabilities = (
        model.predict_proba(test_features)[:, 1]
        if len(test_features)
        else np.array([], dtype=np.float32)
    )
    matching_path, candidate_path = write_outputs(
        output_dir,
        test_reference,
        test_candidates,
        probabilities,
        threshold,
        unique_targets=report["enforce_unique_target_assignment"],
    )
    validate_outputs(matching_path, candidate_path, test_reference, test_target)
    _log("Predicted and validated test files", started)

    # The organizer's validator is authoritative when supplied in student_resource.
    validator = dataset_root.parent / "utils" / "validate_submission.py"
    if validator.is_file():
        subprocess.run(
            [
                sys.executable,
                str(validator),
                "--matching",
                str(matching_path),
                "--candidate",
                str(candidate_path),
                "--test-dir",
                str(dataset_root / "test"),
            ],
            check=True,
        )
        report["organizer_validator"] = "PASS"
    else:
        report["organizer_validator"] = "not supplied; built-in validator passed"

    report["test_candidate_pairs"] = len(test_candidates)
    report["test_predicted_pairs"] = int((probabilities >= threshold).sum())
    report["elapsed_seconds"] = round(time.monotonic() - started, 1)
    report_path = output_dir.parent / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    model.save_model(str(output_dir.parent / "business_matcher.ubj"))
    print(json.dumps({k: v for k, v in report.items() if k != "threshold_curve"}, indent=2))
    print(f"Matching: {matching_path}\nCandidates: {candidate_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-dir", required=True, help="student_resource or dataset folder")
    parser.add_argument("--output-dir", required=True, help="directory for the two scored TSVs")
    parser.add_argument("--topk-name", type=int, default=60)
    parser.add_argument("--topk-address", type=int, default=40)
    parser.add_argument("--topk-combined", type=int, default=40)
    parser.add_argument("--max-candidates", type=int, default=160)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

