"""Pair features for cross-source business entity resolution.

All features come from the challenge records and the candidate generator.  No
business registry, geocoder, or other external entity data is used.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from text_utils import normalize_text


LEGAL_SUFFIXES = {
    "co", "company", "corp", "corporation", "inc", "incorporated", "ltd",
    "limited", "llc", "llp", "plc", "pvt", "private", "pte", "gmbh",
    "sarl", "sas", "sa", "ag", "the",
}
NUMBER_RE = re.compile(r"\b\d+[a-z]?\b")


def _ngrams(value: str, n: int) -> frozenset[str]:
    compact = value.replace(" ", "")
    if not compact:
        return frozenset()
    if len(compact) < n:
        return frozenset((compact,))
    return frozenset(compact[i : i + n] for i in range(len(compact) - n + 1))


def _core_name(name_tokens: tuple[str, ...]) -> tuple[str, ...]:
    result = list(name_tokens)
    while len(result) > 1 and result[-1] in LEGAL_SUFFIXES:
        result.pop()
    return tuple(result)


@dataclass(frozen=True)
class Record:
    entity_id: str
    name: str
    address: str
    country: str
    name_tokens: frozenset[str]
    address_tokens: frozenset[str]
    name_core: str
    name_sorted: str
    address_sorted: str
    name_bigrams: frozenset[str]
    name_trigrams: frozenset[str]
    name_sorted_trigrams: frozenset[str]
    address_bigrams: frozenset[str]
    address_trigrams: frozenset[str]
    address_sorted_trigrams: frozenset[str]
    numbers: frozenset[str]
    first_number: str
    postal_tokens: frozenset[str]
    acronym: str


def _record(row: tuple) -> Record:
    entity_id, raw_name, raw_address, raw_country = row
    name = normalize_text(raw_name)
    address = normalize_text(raw_address)
    country = normalize_text(raw_country)
    name_sequence = tuple(name.split())
    address_sequence = tuple(address.split())
    name_sorted = " ".join(sorted(name_sequence))
    address_sorted = " ".join(sorted(address_sequence))
    numbers_list = NUMBER_RE.findall(address)
    return Record(
        entity_id=str(entity_id),
        name=name,
        address=address,
        country=country,
        name_tokens=frozenset(name_sequence),
        address_tokens=frozenset(address_sequence),
        name_core=" ".join(_core_name(name_sequence)),
        name_sorted=name_sorted,
        address_sorted=address_sorted,
        name_bigrams=_ngrams(name, 2),
        name_trigrams=_ngrams(name, 3),
        name_sorted_trigrams=_ngrams(name_sorted, 3),
        address_bigrams=_ngrams(address, 2),
        address_trigrams=_ngrams(address, 3),
        address_sorted_trigrams=_ngrams(address_sorted, 3),
        numbers=frozenset(numbers_list),
        first_number=numbers_list[0] if numbers_list else "",
        postal_tokens=frozenset(x for x in numbers_list if len(x) >= 5),
        acronym="".join(x[0] for x in name_sequence if x),
    )


def _record_map(data: pd.DataFrame) -> dict[str, Record]:
    columns = ["entity_id", "business_name", "business_address", "country"]
    return {
        record.entity_id: record
        for record in (
            _record(row)
            for row in data[columns].fillna("").itertuples(index=False, name=None)
        )
    }


def _dice(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _containment(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _length_ratio(a: str, b: str) -> float:
    return min(len(a), len(b)) / max(len(a), len(b)) if a and b else 0.0


def _common_prefix_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count / min(len(a), len(b))


FEATURE_COLUMNS = [
    "name_exact", "name_core_exact", "name_token_jaccard", "name_token_containment",
    "name_char2_dice", "name_char3_dice", "name_sorted_char3_dice",
    "name_length_ratio", "name_prefix_ratio", "name_first_token_equal",
    "name_acronym_equal", "address_exact", "address_token_jaccard",
    "address_token_containment", "address_char2_dice", "address_char3_dice",
    "address_sorted_char3_dice", "address_length_ratio", "address_prefix_ratio",
    "address_number_overlap", "address_number_conflict", "address_first_number_equal",
    "address_first_number_conflict", "postal_token_overlap", "postal_token_conflict",
    "country_equal", "country_conflict", "country_missing", "name_present",
    "address_present", "source3", "blocking_score", "route_count",
    "route_name", "route_address", "route_combined", "route_exact",
    "name_fuzz_ratio", "name_fuzz_token_sort", "name_fuzz_token_set",
    "address_fuzz_ratio", "address_fuzz_token_sort", "address_fuzz_token_set",
    "similarity_blend", "name_best_gap", "address_best_gap", "blend_best_gap",
    "blend_rank", "candidate_count",
]


def build_features(
    reference: pd.DataFrame, target: pd.DataFrame, candidates: pd.DataFrame
) -> pd.DataFrame:
    """Return one numeric feature row per candidate, preserving candidate order."""
    if candidates.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS, dtype=np.float32)
    left = _record_map(reference)
    right = _record_map(target)
    values = np.empty((len(candidates), 43), dtype=np.float32)
    for row_index, (s1_id, target_id, block_score, routes) in enumerate(candidates[
        ["source1_entity_id", "candidate_entity_id", "blocking_score", "blocking_routes"]
    ].itertuples(index=False, name=None)):
        a, b = left[s1_id], right[target_id]
        route_text = str(routes).lower()
        name_tokens = tuple(a.name.split())
        other_name_tokens = tuple(b.name.split())
        number_overlap = bool(a.numbers & b.numbers)
        both_numbers = bool(a.numbers and b.numbers)
        postal_overlap = bool(a.postal_tokens & b.postal_tokens)
        both_postal = bool(a.postal_tokens and b.postal_tokens)
        both_countries = bool(a.country and b.country)
        fuzzy = (0.0,) * 6
        values[row_index] = (
            float(bool(a.name and a.name == b.name)),
            float(bool(a.name_core and a.name_core == b.name_core)),
            _jaccard(a.name_tokens, b.name_tokens),
            _containment(a.name_tokens, b.name_tokens),
            _dice(a.name_bigrams, b.name_bigrams),
            _dice(a.name_trigrams, b.name_trigrams),
            _dice(a.name_sorted_trigrams, b.name_sorted_trigrams),
            _length_ratio(a.name, b.name),
            _common_prefix_ratio(a.name, b.name),
            float(bool(name_tokens and other_name_tokens and name_tokens[0] == other_name_tokens[0])),
            float(bool(a.acronym and a.acronym == b.acronym)),
            float(bool(a.address and a.address == b.address)),
            _jaccard(a.address_tokens, b.address_tokens),
            _containment(a.address_tokens, b.address_tokens),
            _dice(a.address_bigrams, b.address_bigrams),
            _dice(a.address_trigrams, b.address_trigrams),
            _dice(a.address_sorted_trigrams, b.address_sorted_trigrams),
            _length_ratio(a.address, b.address),
            _common_prefix_ratio(a.address, b.address),
            float(number_overlap),
            float(both_numbers and not number_overlap),
            float(bool(a.first_number and a.first_number == b.first_number)),
            float(bool(a.first_number and b.first_number and a.first_number != b.first_number)),
            float(postal_overlap),
            float(both_postal and not postal_overlap),
            float(both_countries and a.country == b.country),
            float(both_countries and a.country != b.country),
            float(not both_countries),
            float(bool(a.name and b.name)),
            float(bool(a.address and b.address)),
            float(str(target_id).startswith("S3-")),
            float(block_score),
            float(len([x for x in re.split(r"[,|;+ ]+", route_text) if x])),
            float("name" in route_text),
            float("address" in route_text),
            float("combined" in route_text),
            float("exact" in route_text),
            *fuzzy,
        )
    values[:, 37:40] = values[:, [5, 6, 3]]
    values[:, 40:43] = values[:, [15, 16, 13]]
    frame = pd.DataFrame(values, columns=FEATURE_COLUMNS[:43], copy=False)
    frame["similarity_blend"] = (
        0.45 * frame["name_char3_dice"]
        + 0.35 * frame["address_char3_dice"]
        + 0.20 * frame["name_token_containment"]
    ).astype(np.float32)
    groups = candidates["source1_entity_id"].reset_index(drop=True)
    frame["name_best_gap"] = (
        frame.groupby(groups, sort=False)["name_char3_dice"].transform("max")
        - frame["name_char3_dice"]
    ).to_numpy(dtype=np.float32)
    frame["address_best_gap"] = (
        frame.groupby(groups, sort=False)["address_char3_dice"].transform("max")
        - frame["address_char3_dice"]
    ).to_numpy(dtype=np.float32)
    frame["blend_best_gap"] = (
        frame.groupby(groups, sort=False)["similarity_blend"].transform("max")
        - frame["similarity_blend"]
    ).to_numpy(dtype=np.float32)
    frame["blend_rank"] = frame.groupby(groups, sort=False)["similarity_blend"].rank(
        method="min", ascending=False
    ).to_numpy(dtype=np.float32)
    frame["candidate_count"] = groups.groupby(groups, sort=False).transform("size").to_numpy(
        dtype=np.float32
    )
    return frame[FEATURE_COLUMNS]

