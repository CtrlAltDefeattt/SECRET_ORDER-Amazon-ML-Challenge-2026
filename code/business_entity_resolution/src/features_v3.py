"""Address detail features for distinguishing near-identical businesses."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from text_utils import normalize_text


_NUM = re.compile(r"\b\d+[a-z]?\b")
EXTRA_COLUMNS = [
    "number_set_jaccard", "number_sequence_ratio", "number_exact_sequence",
    "number_count_difference", "second_number_equal", "second_number_conflict",
    "third_number_equal", "third_number_conflict", "number_prefix_match",
    "address_tail_ratio", "address_tail_token_set", "address_head_ratio",
    "source_address_present", "target_address_present",
]


def _text(name: str, address: str) -> tuple[str, tuple[str, ...], str, str]:
    normalized = normalize_text(address)
    words = normalized.split()
    numbers = tuple(_NUM.findall(normalized))
    return normalized, numbers, " ".join(words[-5:]), " ".join(words[:5])


def _ratio(a: str, b: str) -> float:
    return fuzz.ratio(a, b)/100 if a and b else 0.0


def add_features(reference: pd.DataFrame, target: pd.DataFrame,
                 candidates: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    if len(candidates) != len(base):
        raise ValueError("Candidate and feature rows differ")
    if candidates.empty:
        return base.assign(**{name: pd.Series(dtype=np.float32) for name in EXTRA_COLUMNS})
    left={entity_id:_text(name,address) for entity_id,name,address in reference[
        ["entity_id","business_name","business_address"]].itertuples(index=False,name=None)}
    right={entity_id:_text(name,address) for entity_id,name,address in target[
        ["entity_id","business_name","business_address"]].itertuples(index=False,name=None)}
    out=np.empty((len(candidates),len(EXTRA_COLUMNS)),dtype=np.float32)
    for i,(left_id,right_id) in enumerate(candidates[
        ["source1_entity_id","candidate_entity_id"]].itertuples(index=False,name=None)):
        a,an,atail,ahead=left[left_id]
        b,bn,btail,bhead=right[right_id]
        aset,bset=set(an),set(bn)
        overlap=len(aset&bset)
        union=len(aset|bset)
        second=bool(len(an)>1 and len(bn)>1)
        third=bool(len(an)>2 and len(bn)>2)
        prefix=sum(x==y for x,y in zip(an,bn))
        out[i]=(
            overlap/union if union else 0.0,
            _ratio(" ".join(an)," ".join(bn)),
            float(bool(an and an==bn)),
            abs(len(an)-len(bn)),
            float(second and an[1]==bn[1]),
            float(second and an[1]!=bn[1]),
            float(third and an[2]==bn[2]),
            float(third and an[2]!=bn[2]),
            prefix/max(1,min(len(an),len(bn))),
            _ratio(atail,btail),
            fuzz.token_set_ratio(atail,btail)/100 if atail and btail else 0.0,
            _ratio(ahead,bhead),
            float(bool(a)),float(bool(b)),
        )
    return pd.concat([base.reset_index(drop=True),pd.DataFrame(out,columns=EXTRA_COLUMNS)],axis=1)

