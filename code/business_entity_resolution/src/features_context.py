"""Evidence supplied by other candidate records, without labels or predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from features_v2 import _text


CONTEXT_COLUMNS = [
    "context_name", "context_address", "context_both", "context_name_anchor_address",
    "context_address_anchor_name", "context_best_anchor", "context_strong_count",
    "context_very_strong_count", "context_best_name", "context_best_address",
    "context_name_sorted", "context_address_sorted",
]


def add_features(target: pd.DataFrame, candidates: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    if len(base) != len(candidates):
        raise ValueError("Candidate/feature row mismatch")
    if candidates.empty:
        return base.assign(**{name: pd.Series(dtype=np.float32) for name in CONTEXT_COLUMNS})
    records = {entity_id: _text(name, address) for entity_id, name, address in target[
        ["entity_id", "business_name", "business_address"]].itertuples(index=False, name=None)}
    out = np.zeros((len(candidates), len(CONTEXT_COLUMNS)), dtype=np.float32)
    for positions in candidates.groupby("source1_entity_id", sort=False).indices.values():
        group = base.iloc[positions]
        n = group.name_ascii_core_rf_ratio.to_numpy()
        a = group.address_ascii_rf_ratio.to_numpy()
        ns = group.name_ascii_rf_set.to_numpy()
        ads = group.address_ascii_rf_set.to_numpy()
        strength = np.sqrt(np.maximum(n, ns*.90) * np.maximum(a, ads*.90))
        anchors = np.unique(np.r_[np.argsort(strength)[-4:], np.argsort(n)[-2:], np.argsort(a)[-2:]])
        text = [records[x] for x in candidates.iloc[positions].candidate_entity_id]
        names = [x.core_ascii for x in text]
        addresses = [x.address_ascii for x in text]
        mn = process.cdist(names, [names[j] for j in anchors], scorer=fuzz.ratio, workers=1)/100
        ma = process.cdist(addresses, [addresses[j] for j in anchors], scorer=fuzz.ratio, workers=1)/100
        sn = process.cdist(names, [names[j] for j in anchors], scorer=fuzz.token_sort_ratio, workers=1)/100
        sa = process.cdist(addresses, [addresses[j] for j in anchors], scorer=fuzz.token_sort_ratio, workers=1)/100
        for j, anchor in enumerate(anchors):
            mn[anchor, j] = ma[anchor, j] = sn[anchor, j] = sa[anchor, j] = 0
        # Empty values never constitute matching evidence.
        ma[np.asarray([not x for x in addresses])] = 0
        sa[np.asarray([not x for x in addresses])] = 0
        ma[:, np.asarray([not addresses[j] for j in anchors])] = 0
        sa[:, np.asarray([not addresses[j] for j in anchors])] = 0
        weight = strength[anchors][None, :]
        both = np.sqrt(mn*ma)
        best = np.argmax(both*weight, axis=1)
        out[positions] = np.column_stack([
            (mn*weight).max(axis=1), (ma*weight).max(axis=1),
            (both*weight).max(axis=1), (mn*a[anchors][None,:]).max(axis=1),
            (ma*n[anchors][None,:]).max(axis=1), weight[0,best],
            ((both>.8)&(weight>.8)).sum(axis=1),
            ((both>.9)&(weight>.9)).sum(axis=1),
            mn[np.arange(len(positions)),best], ma[np.arange(len(positions)),best],
            (sn*weight).max(axis=1), (sa*weight).max(axis=1),
        ])
    return pd.concat([base.reset_index(drop=True), pd.DataFrame(out, columns=CONTEXT_COLUMNS)], axis=1)

