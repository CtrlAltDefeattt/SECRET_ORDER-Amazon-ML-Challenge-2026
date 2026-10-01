"""Exact challenge metric and validation threshold selection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def pair_labels(candidates: pd.DataFrame, truth: dict[str, set[str]]) -> np.ndarray:
    """Mark candidate pairs that occur in the training ground truth."""
    return np.fromiter(
        (
            target_id in truth.get(source_id, set())
            for source_id, target_id in candidates[
                ["source1_entity_id", "candidate_entity_id"]
            ].itertuples(index=False, name=None)
        ),
        dtype=np.uint8,
        count=len(candidates),
    )


def candidate_recall(candidates: pd.DataFrame, truth: dict[str, set[str]]) -> float:
    total = sum(len(ids) for ids in truth.values())
    return float(pair_labels(candidates, truth).sum() / total) if total else 1.0


def macro_f05(
    reference_ids: list[str],
    candidates: pd.DataFrame,
    probabilities: np.ndarray,
    truth: dict[str, set[str]],
    threshold: float,
    unique_targets: bool = False,
) -> float:
    """Macro average across *all* S1 rows, including those with zero candidates."""
    if len(candidates) != len(probabilities):
        raise ValueError("One probability is required per candidate pair")
    ids = pd.Index(reference_ids)
    if not ids.is_unique:
        raise ValueError("Reference entity IDs must be unique")
    group = ids.get_indexer(candidates["source1_entity_id"])
    if (group < 0).any():
        raise ValueError("Candidate source ID missing from reference IDs")
    labels = pair_labels(candidates, truth)
    effective = _unique_probabilities(candidates, probabilities) if unique_targets else probabilities
    return _score_indexed(ids, group, labels, effective, truth, threshold)


def _unique_probabilities(candidates: pd.DataFrame, probabilities: np.ndarray) -> np.ndarray:
    """Keep only the highest-scoring Source 1 assignment for each target ID."""
    if len(probabilities) == 0:
        return probabilities.copy()
    ordered = pd.DataFrame(
        {
            "target": candidates["candidate_entity_id"].to_numpy(),
            "probability": probabilities,
            "position": np.arange(len(probabilities)),
        }
    ).sort_values(
        ["target", "probability", "position"],
        ascending=[True, False, True],
        kind="stable",
    )
    keep = ordered.drop_duplicates("target")["position"].to_numpy(dtype=np.int64)
    effective = np.full(len(probabilities), -1.0, dtype=np.float32)
    effective[keep] = probabilities[keep]
    return effective


def _score_indexed(
    reference_ids: pd.Index,
    group: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    truth: dict[str, set[str]],
    threshold: float,
) -> float:
    positive = probabilities >= threshold
    predicted = np.bincount(group[positive], minlength=len(reference_ids))
    tp = np.bincount(group[positive & (labels == 1)], minlength=len(reference_ids))
    true_count = np.fromiter(
        (len(truth.get(entity_id, set())) for entity_id in reference_ids),
        dtype=np.int32,
        count=len(reference_ids),
    )
    scores = np.zeros(len(reference_ids), dtype=np.float64)
    singleton = true_count == 0
    scores[singleton] = (predicted[singleton] == 0).astype(np.float64)
    non_singleton = ~singleton
    scores[non_singleton] = (
        1.25 * tp[non_singleton]
        / (0.25 * true_count[non_singleton] + predicted[non_singleton])
    )
    return float(scores.mean()) if len(scores) else 0.0


def select_threshold(
    reference_ids: list[str],
    candidates: pd.DataFrame,
    probabilities: np.ndarray,
    truth: dict[str, set[str]],
) -> tuple[float, float, bool, list[dict[str, float]]]:
    """Choose a validation threshold on the actual macro F0.5 metric."""
    ids = pd.Index(reference_ids)
    group = ids.get_indexer(candidates["source1_entity_id"])
    if (group < 0).any():
        raise ValueError("Candidate source ID missing from validation IDs")
    labels = pair_labels(candidates, truth)
    if len(probabilities):
        quantiles = np.quantile(probabilities, np.linspace(0.50, 1.0, 101))
        grid = np.unique(
            np.clip(np.r_[0.0, 1.0, np.linspace(0.01, 0.99, 99), quantiles], 0.0, 1.0)
        )
    else:
        grid = np.array([1.0])
    results = []
    for unique_targets in (False, True):
        effective = (
            _unique_probabilities(candidates, probabilities)
            if unique_targets
            else probabilities
        )
        for threshold in grid:
            results.append(
                {
                    "threshold": float(threshold),
                    "unique_targets": unique_targets,
                    "macro_f05": _score_indexed(
                        ids, group, labels, effective, truth, float(threshold)
                    ),
                }
            )
    # Ties favor the higher threshold and target uniqueness for precision.
    best = max(
        results,
        key=lambda row: (row["macro_f05"], row["threshold"], row["unique_targets"]),
    )
    return best["threshold"], best["macro_f05"], best["unique_targets"], results

