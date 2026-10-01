"""Refit the India candidate-context LightGBM from organizer training labels.

This documents the fitting procedure; use packaged weights for exact v6 replay.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from candidates import DiskCandidateIndex
from features import build_features
from features_v2 import add_features as add_text_features
from features_v3 import add_features as add_address_features
from features_context import add_features as add_context_features
from io_utils import find_dataset_root
from learner import _validation_split
from metrics import pair_labels
from streaming_io import sample_reference, sampled_truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--training-entities", type=int, default=50000)
    parser.add_argument("--chunk", type=int, default=500)
    args = parser.parse_args()
    if args.chunk < 1 or args.training_entities <= 5000:
        parser.error("--chunk must be positive and --training-entities > 5000")
    data = find_dataset_root(args.data.resolve())
    train = data / "train"
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    initial = sample_reference(train / "train_source1.tsv", 10000)
    _, original_validation_ids = _validation_split(initial)
    original = initial.loc[initial.entity_id.isin(original_validation_ids)].reset_index(drop=True)
    sampled = sample_reference(train / "train_source1.tsv", args.training_entities, seed=2027)
    sampled = sampled.loc[~sampled.entity_id.isin(original_validation_ids)].sample(
        frac=1, random_state=2026
    ).reset_index(drop=True)
    fit = sampled.iloc[:-5000].reset_index(drop=True)
    second = sampled.iloc[-5000:].reset_index(drop=True)
    reference = pd.concat([sampled, original], ignore_index=True)
    truth = sampled_truth(train / "train_ground_truth.tsv", set(reference.entity_id))

    index = DiskCandidateIndex(
        [train / "train_source2.tsv", train / "train_source3.tsv"], work / "train_index"
    )
    try:
        for start in range(0, len(reference), args.chunk):
            feature_path = work / f"features_{start:06d}.parquet"
            pair_path = work / f"pairs_{start:06d}.parquet"
            if feature_path.exists() and pair_path.exists():
                continue
            chunk = reference.iloc[start:start + args.chunk].reset_index(drop=True)
            pairs, targets = index.query(chunk, max_candidates=40)
            features = add_context_features(
                targets, pairs,
                add_address_features(
                    chunk, targets, pairs,
                    add_text_features(chunk, targets, pairs,
                                      build_features(chunk, targets, pairs)),
                ),
            )
            pairs.to_parquet(pair_path, index=False)
            features.to_parquet(feature_path, index=False)
            if start % 5000 == 0:
                print(f"Context features: {start + len(chunk):,}/{len(reference):,}", flush=True)
    finally:
        index.close()

    starts = range(0, len(reference), args.chunk)
    pairs = pd.concat((pd.read_parquet(work / f"pairs_{n:06d}.parquet") for n in starts),
                      ignore_index=True)
    features = pd.concat((pd.read_parquet(work / f"features_{n:06d}.parquet") for n in starts),
                         ignore_index=True)
    labels = pair_labels(pairs, truth)
    country = pairs.source1_entity_id.map(reference.set_index("entity_id").country)
    fit_mask = pairs.source1_entity_id.isin(set(fit.entity_id)).to_numpy() & country.eq("India").to_numpy()
    validation_mask = pairs.source1_entity_id.isin(set(original.entity_id)).to_numpy() & country.eq("India").to_numpy()
    model = lgb.LGBMClassifier(
        n_estimators=2600, learning_rate=0.035, num_leaves=31, max_depth=8,
        min_child_samples=50, colsample_bytree=0.9, subsample=0.9,
        subsample_freq=1, reg_lambda=3, reg_alpha=0.1,
        objective="binary", random_state=2026, n_jobs=4, verbosity=-1,
    )
    model.fit(features.loc[fit_mask], labels[fit_mask],
              eval_set=[(features.loc[validation_mask], labels[validation_mask])],
              eval_metric="average_precision",
              callbacks=[lgb.early_stopping(120, verbose=False)])
    model.booster_.save_model(str(args.model_out))
    report = {"model": str(args.model_out), "fit_pairs": int(fit_mask.sum()),
              "validation_pairs": int(validation_mask.sum()),
              "second_holdout_sources": len(second),
              "best_iteration": int(model.best_iteration_),
              "feature_columns": list(features.columns),
              "note": "Optional retraining; packaged fitted weights are the exact replay path."}
    args.model_out.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

