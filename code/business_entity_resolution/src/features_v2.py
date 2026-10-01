"""Additional text similarity features for the second challenge model."""
from __future__ import annotations

from dataclasses import dataclass

from anyascii import anyascii
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from features import LEGAL_SUFFIXES
from text_utils import normalize_text


@dataclass(frozen=True)
class _Text:
    name: str
    address: str
    name_ascii: str
    address_ascii: str
    core_name: str
    core_ascii: str


def _core(name: str) -> str:
    words = name.split()
    while len(words) > 1 and words[-1] in LEGAL_SUFFIXES:
        words.pop()
    return " ".join(words)


def _text(raw_name: str, raw_address: str) -> _Text:
    name = normalize_text(raw_name)
    address = normalize_text(raw_address)
    name_ascii = normalize_text(anyascii(name)) if not name.isascii() else name
    address_ascii = normalize_text(anyascii(address)) if not address.isascii() else address
    return _Text(name, address, name_ascii, address_ascii, _core(name), _core(name_ascii))


def _ratio(a: str, b: str) -> float:
    return fuzz.ratio(a, b) / 100 if a and b else 0.0


def _set(a: str, b: str) -> float:
    return fuzz.token_set_ratio(a, b) / 100 if a and b else 0.0


def _sort(a: str, b: str) -> float:
    return fuzz.token_sort_ratio(a, b) / 100 if a and b else 0.0


def _partial(a: str, b: str) -> float:
    return fuzz.partial_ratio(a, b) / 100 if a and b else 0.0


RAW_EXTRA_COLUMNS = [
    "name_rf_ratio", "name_rf_set", "name_rf_sort", "name_rf_partial",
    "name_core_rf_ratio", "name_core_rf_set", "name_core_rf_sort",
    "address_rf_ratio", "address_rf_set", "address_rf_sort", "address_rf_partial",
    "name_ascii_rf_ratio", "name_ascii_rf_set", "name_ascii_rf_sort",
    "name_ascii_core_rf_ratio", "name_ascii_core_rf_set",
    "address_ascii_rf_ratio", "address_ascii_rf_set",
    "name_ascii_exact", "name_ascii_core_exact", "name_script_diff",
]
EXTRA_COLUMNS = RAW_EXTRA_COLUMNS + [
    "name_ascii_best_gap", "address_rf_best_gap", "ascii_blend",
    "ascii_blend_best_gap", "ascii_blend_rank",
]


def add_features(reference: pd.DataFrame, target: pd.DataFrame,
                 candidates: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Append RapidFuzz and script-folded features without changing pair order."""
    if len(candidates) != len(base):
        raise ValueError("Candidate and base feature rows differ")
    if candidates.empty:
        return base.assign(**{name: pd.Series(dtype=np.float32) for name in EXTRA_COLUMNS})
    left = {
        entity_id: _text(name, address)
        for entity_id, name, address in reference[
            ["entity_id", "business_name", "business_address"]
        ].itertuples(index=False, name=None)
    }
    right = {
        entity_id: _text(name, address)
        for entity_id, name, address in target[
            ["entity_id", "business_name", "business_address"]
        ].itertuples(index=False, name=None)
    }
    output = np.empty((len(candidates), len(RAW_EXTRA_COLUMNS)), dtype=np.float32)
    for position, (left_id, right_id) in enumerate(candidates[
        ["source1_entity_id", "candidate_entity_id"]
    ].itertuples(index=False, name=None)):
        a, b = left[left_id], right[right_id]
        output[position] = (
            _ratio(a.name, b.name), _set(a.name, b.name),
            _sort(a.name, b.name), _partial(a.name, b.name),
            _ratio(a.core_name, b.core_name), _set(a.core_name, b.core_name),
            _sort(a.core_name, b.core_name),
            _ratio(a.address, b.address), _set(a.address, b.address),
            _sort(a.address, b.address), _partial(a.address, b.address),
            _ratio(a.name_ascii, b.name_ascii), _set(a.name_ascii, b.name_ascii),
            _sort(a.name_ascii, b.name_ascii),
            _ratio(a.core_ascii, b.core_ascii), _set(a.core_ascii, b.core_ascii),
            _ratio(a.address_ascii, b.address_ascii), _set(a.address_ascii, b.address_ascii),
            float(bool(a.name_ascii and a.name_ascii == b.name_ascii)),
            float(bool(a.core_ascii and a.core_ascii == b.core_ascii)),
            float(a.name != a.name_ascii or b.name != b.name_ascii),
        )
    extra = pd.DataFrame(output, columns=RAW_EXTRA_COLUMNS)
    extra["ascii_blend"] = (
        .45*extra.name_ascii_rf_set + .30*extra.address_ascii_rf_set
        + .25*extra.name_ascii_core_rf_ratio
    ).astype(np.float32)
    groups = candidates.source1_entity_id.reset_index(drop=True)
    for feature, gap in (
        ("name_ascii_rf_set", "name_ascii_best_gap"),
        ("address_rf_set", "address_rf_best_gap"),
        ("ascii_blend", "ascii_blend_best_gap"),
    ):
        extra[gap] = (
            extra.groupby(groups, sort=False)[feature].transform("max") - extra[feature]
        ).to_numpy(dtype=np.float32)
    extra["ascii_blend_rank"] = extra.groupby(groups, sort=False)["ascii_blend"].rank(
        method="min", ascending=False
    ).to_numpy(dtype=np.float32)
    return pd.concat([base.reset_index(drop=True), extra[EXTRA_COLUMNS]], axis=1)

