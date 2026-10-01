"""Apache-2.0 XGBoost pair classifier trained only on challenge labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from metrics import pair_labels, select_threshold


SEED = 2026


def _validation_split(reference: pd.DataFrame) -> tuple[set[str], set[str]]:
    ids = reference["entity_id"].astype(str)
    if len(ids) < 10:
        raise ValueError("Need at least 10 Source 1 training records for validation")
    countries = reference["country"].fillna("").astype(str).str.lower()
    counts = countries.value_counts()
    stratify = countries if (counts >= 2).all() else None
    left, right = train_test_split(
        ids.to_numpy(), test_size=0.2, random_state=SEED, stratify=stratify
    )
    return set(left), set(right)


def _hard_negative_sample(
    candidates: pd.DataFrame,
    features: pd.DataFrame,
    labels: np.ndarray,
    allowed: np.ndarray,
    max_negative_per_entity: int = 60,
) -> np.ndarray:
    """Retain all positives and the most confusing generated negatives."""
    eligible = np.flatnonzero(allowed)
    if len(eligible) == 0:
        return eligible
    if len(eligible) <= 500_000:
        return eligible
    ranks = features["similarity_blend"].to_numpy()
    groups = candidates["source1_entity_id"].to_numpy()
    working = pd.DataFrame(
        {"position": eligible, "source": groups[eligible], "score": ranks[eligible]}
    )
    positive = eligible[labels[eligible] == 1]
    negatives = working.loc[labels[eligible] == 0]
    hard = negatives.sort_values(
        ["source", "score", "position"], ascending=[True, False, True], kind="stable"
    ).groupby("source", sort=False).head(max_negative_per_entity)
    return np.unique(np.r_[positive, hard["position"].to_numpy(dtype=np.int64)])


def _make_model(n_estimators: int = 800, early_stopping: bool = False) -> XGBClassifier:
    kwargs = dict(
        n_estimators=n_estimators,
        max_depth=5,
        learning_rate=0.045,
        subsample=0.90,
        colsample_bytree=0.90,
        min_child_weight=3,
        reg_lambda=3.0,
        reg_alpha=0.1,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=SEED,
        n_jobs=4,
    )
    if early_stopping:
        kwargs["early_stopping_rounds"] = 55
    return XGBClassifier(**kwargs)


def train_model(
    reference: pd.DataFrame,
    candidates: pd.DataFrame,
    features: pd.DataFrame,
    truth: dict[str, set[str]],
) -> tuple[XGBClassifier, float, dict]:
    """Validate by S1 entity, tune macro F0.5, then refit on all train pairs."""
    if len(candidates) != len(features):
        raise ValueError("Feature and candidate rows must align")
    labels = pair_labels(candidates, truth)
    if labels.sum() < 3:
        raise ValueError(
            "Fewer than 3 positive pairs survived blocking; inspect dataset and candidates"
        )
    fit_ids, val_ids = _validation_split(reference)
    id_series = candidates["source1_entity_id"]
    fit_mask = id_series.isin(fit_ids).to_numpy()
    val_mask = id_series.isin(val_ids).to_numpy()
    fit_positions = _hard_negative_sample(candidates, features, labels, fit_mask)
    if labels[fit_positions].sum() == 0 or labels[val_mask].sum() == 0:
        raise ValueError("Train or validation contains no positive candidate pairs")
    val_features = features.loc[val_mask]
    model = _make_model(early_stopping=True)
    model.fit(
        features.iloc[fit_positions],
        labels[fit_positions],
        eval_set=[(val_features, labels[val_mask])],
        verbose=False,
    )
    probabilities = model.predict_proba(val_features)[:, 1]
    val_reference_ids = reference.loc[
        reference["entity_id"].isin(val_ids), "entity_id"
    ].astype(str).tolist()
    val_candidates = candidates.loc[val_mask]
    threshold, score, unique_targets, curve = select_threshold(
        val_reference_ids, val_candidates, probabilities, truth
    )
    best_iteration = int(getattr(model, "best_iteration", 799)) + 1
    all_positions = _hard_negative_sample(
        candidates, features, labels, np.ones(len(candidates), dtype=bool)
    )
    final_model = _make_model(n_estimators=max(50, best_iteration))
    final_model.fit(features.iloc[all_positions], labels[all_positions], verbose=False)
    report = {
        "validation_entities": len(val_reference_ids),
        "validation_positive_pairs": int(labels[val_mask].sum()),
        "validation_macro_f05": float(score),
        "chosen_probability_threshold": float(threshold),
        "enforce_unique_target_assignment": bool(unique_targets),
        "selected_trees": max(50, best_iteration),
        "training_candidates": len(candidates),
        "training_positive_candidates": int(labels.sum()),
        "fitted_pairs": int(len(all_positions)),
        "threshold_curve": curve,
    }
    return final_model, threshold, report

