"""Disk-backed, open-country candidate generation for very large ER sources.

The index contains compact sorted 64-bit blocking keys and a memory-mapped
Arrow copy of Source 2/3.  Building it scans the target TSVs once.  Queries
look up exact, token, and token-combination keys, then rank a bounded pool
using name and address similarity.  No external entity or location data is
used.  The index can be reused for all Source 1 chunks of a split.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq


try:
    from .text_utils import normalize_country, normalize_text
except ImportError:  # Notebook/script import.
    from text_utils import normalize_country, normalize_text


SOURCE_COLUMNS = ["entity_id", "business_name", "business_address", "country"]
PAIR_COLUMNS = ["source1_entity_id", "candidate_entity_id", "blocking_score", "blocking_routes"]
_ARROW_COLUMNS = SOURCE_COLUMNS + ["normalized_name", "normalized_address"]
_ARROW_SCHEMA = pa.schema([(name, pa.string()) for name in _ARROW_COLUMNS])
_NUMBER = re.compile(r"\d+")

_NAME_STOP = frozenset({
    "a", "an", "and", "of", "the", "for", "at", "by", "in", "inc", "incorporated",
    "llc", "llp", "ltd", "limited", "pvt", "private", "co", "company", "corp",
    "corporation", "plc", "gmbh", "sarl", "sa", "sasu", "pte", "presents",
})
_ADDRESS_STOP = frozenset({
    "street", "st", "road", "rd", "avenue", "ave", "drive", "dr", "lane", "ln",
    "boulevard", "blvd", "highway", "hwy", "apartment", "apt", "suite", "unit",
    "floor", "building", "block", "near", "behind", "opposite", "sector",
    "north", "south", "east", "west", "no", "number", "plot", "house",
})
_ADDRESS_ALIASES = {
    "st": "street", "rd": "road", "ave": "avenue", "dr": "drive", "ln": "lane",
    "blvd": "boulevard", "hwy": "highway", "apt": "apartment",
}
_ROUTE_WEIGHTS = {
    "name_exact": 2.4,
    "address_exact": 2.6,
    "name_token": 0.85,
    "address_token": 0.8,
    "combined_name_address": 2.0,
    "address_number": 1.8,
    "address_pair": 1.5,
}
_ROUTE_CAPS = {
    "name_exact": 600,
    "address_exact": 600,
    "name_token": 1_500,
    "address_token": 1_500,
    "combined_name_address": 1_000,
    "address_number": 1_000,
    "address_pair": 1_000,
}
_ROUTE_ORDER = {name: i for i, name in enumerate(_ROUTE_WEIGHTS)}


def _country_code(country: str) -> int:
    return (zlib.crc32(country.encode("utf-8")) + 1) & 0xFFFFFFFF if country else 0


def _key(route: str, payload: str) -> int:
    # BLAKE2 is deterministic across processes and Python versions.  Distinct
    # route prefixes prevent a name token from colliding with an address key.
    data = (route + "\x1f" + payload).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def _selected_tokens(text: str, stop: frozenset[str], limit: int) -> list[str]:
    unique = {word for word in text.split() if len(word) >= 3 and word not in stop and not word.isdecimal()}
    return sorted(unique, key=lambda word: (-len(word), word))[:limit]


def _numbers(address: str) -> list[str]:
    result = []
    for raw in _NUMBER.findall(address):
        cleaned = raw.lstrip("0") or "0"
        if cleaned not in result:
            result.append(cleaned)
        if len(result) == 2:
            break
    return result


def _canonical_name(name: str) -> str:
    words = [word for word in name.split() if word not in _NAME_STOP]
    return " ".join(words) if words else name


def _canonical_address(address: str) -> str:
    words = [_ADDRESS_ALIASES.get(word, word) for word in address.split()]
    words = [(word.lstrip("0") or "0") if word.isdecimal() else word for word in words]
    return " ".join(sorted(words))


def _signatures(name: str, address: str, expanded: bool = False) -> list[tuple[int, str]]:
    """Make complementary keys; every operation uses only supplied fields."""
    result: list[tuple[int, str]] = []
    if name:
        result.append((_key("name_exact", _canonical_name(name)), "name_exact"))
    if address:
        result.append((_key("address_exact", _canonical_address(address)), "address_exact"))

    name_words = _selected_tokens(name, _NAME_STOP, 5 if expanded else 3)
    address_words = _selected_tokens(address, _ADDRESS_STOP, 7 if expanded else 4)
    numbers = _numbers(address)
    for word in name_words:
        result.append((_key("name_token", word), "name_token"))
    for word in address_words:
        result.append((_key("address_token", word), "address_token"))
    for name_word in name_words[:2]:
        for address_word in address_words[:5 if expanded else 3]:
            result.append((_key("combined_name_address", name_word + "\x1f" + address_word), "combined_name_address"))
    for number in numbers:
        for address_word in address_words[:5 if expanded else 3]:
            result.append((_key("address_number", number + "\x1f" + address_word), "address_number"))
    for i, first in enumerate(address_words):
        for second in address_words[i + 1:]:
            ordered = sorted((first, second))
            result.append((_key("address_pair", ordered[0] + "\x1f" + ordered[1]), "address_pair"))
    return result


def _similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    a, b = set(left.split()), set(right.split())
    return len(a & b) / max(1, len(a | b))


class DiskCandidateIndex:
    """Reusable target index for chunked Source 1 inference.

    Parameters
    ----------
    target_paths:
        Source 2 and Source 3 TSV paths in the desired target order.
    index_dir:
        Directory for the sorted key index and Arrow target store.  Use
        separate directories for train and test; a completed index is reused.
    rebuild:
        Rebuild even when the input file sizes and timestamps are unchanged.

    ``query`` returns a candidate-pair DataFrame and a target subset whose
    four columns are ready for the downstream feature builder.  Empty Source 1
    rows simply contribute no candidate pairs.
    """

    def __init__(
        self,
        target_paths: Iterable[str | Path],
        index_dir: str | Path,
        rebuild: bool = False,
        target_chunk_size: int = 50_000,
    ) -> None:
        self.target_paths = [Path(path).expanduser().resolve() for path in target_paths]
        if not self.target_paths:
            raise ValueError("target_paths must contain at least one TSV file")
        self.index_dir = Path(index_dir).expanduser().resolve()
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._metadata_path = self.index_dir / "metadata.json"
        expected_sources = [
            {"path": str(path), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in self.target_paths
        ]
        valid_existing = False
        if self._metadata_path.is_file() and not rebuild:
            with self._metadata_path.open(encoding="utf-8") as handle:
                meta = json.load(handle)
            valid_existing = meta.get("version") == 2 and meta.get("sources") == expected_sources
            valid_existing &= all((self.index_dir / filename).is_file() for filename in
                                  ("keys.npy", "docs.npy", "country.bin", "target.arrow"))
        if not valid_existing:
            self._build(expected_sources, target_chunk_size)
        self.keys = np.load(self.index_dir / "keys.npy", mmap_mode="r")
        self.docs = np.load(self.index_dir / "docs.npy", mmap_mode="r")
        self.country = np.memmap(self.index_dir / "country.bin", dtype="<u4", mode="r")
        self._arrow_source = pa.memory_map(str(self.index_dir / "target.arrow"), "r")
        self._arrow_reader = ipc.open_file(self._arrow_source)
        self._target_table = self._arrow_reader.read_all()
        if len(self.country) != self._target_table.num_rows or len(self.keys) != len(self.docs):
            raise ValueError("Candidate index files have inconsistent lengths; rebuild the index")
        self.last_stats: dict[str, int | float] = {}

    def _build(self, expected_sources: list[dict], target_chunk_size: int) -> None:
        key_temp = self.index_dir / "keys.unsorted.bin"
        doc_temp = self.index_dir / "docs.unsorted.bin"
        country_path = self.index_dir / "country.bin"
        arrow_path = self.index_dir / "target.arrow"
        for path in (key_temp, doc_temp, country_path, arrow_path, self._metadata_path):
            path.unlink(missing_ok=True)

        row_count = 0
        signature_count = 0
        with key_temp.open("wb") as key_out, doc_temp.open("wb") as doc_out, \
                country_path.open("wb") as country_out, pa.OSFile(str(arrow_path), "wb") as arrow_out, \
                ipc.new_file(arrow_out, _ARROW_SCHEMA) as arrow_writer:
            for path in self.target_paths:
                chunks = pd.read_csv(
                    path, sep="\t", dtype=str, keep_default_na=False,
                    na_filter=False, chunksize=target_chunk_size,
                )
                for chunk in chunks:
                    if list(chunk.columns) != SOURCE_COLUMNS:
                        raise ValueError(f"Unexpected columns in {path}: {list(chunk.columns)}")
                    chunk = chunk.reset_index(drop=True)
                    names = [normalize_text(value) for value in chunk["business_name"]]
                    addresses = [normalize_text(value) for value in chunk["business_address"]]
                    countries = [normalize_country(value) for value in chunk["country"]]
                    country_codes = np.fromiter((_country_code(value) for value in countries), dtype="<u4", count=len(chunk))
                    country_codes.tofile(country_out)
                    arrow_chunk = chunk[SOURCE_COLUMNS].copy()
                    arrow_chunk["normalized_name"] = names
                    arrow_chunk["normalized_address"] = addresses
                    arrow_writer.write_table(pa.Table.from_pandas(
                        arrow_chunk, schema=_ARROW_SCHEMA, preserve_index=False
                    ))

                    key_buffer: list[int] = []
                    doc_buffer: list[int] = []
                    for offset, (name, address) in enumerate(zip(names, addresses)):
                        doc = row_count + offset
                        if doc > np.iinfo(np.uint32).max:
                            raise ValueError("Target contains more rows than the uint32 index supports")
                        signatures = _signatures(name, address)
                        key_buffer.extend(key for key, _ in signatures)
                        doc_buffer.extend([doc] * len(signatures))
                    np.asarray(key_buffer, dtype="<u8").tofile(key_out)
                    np.asarray(doc_buffer, dtype="<u4").tofile(doc_out)
                    row_count += len(chunk)
                    signature_count += len(key_buffer)
                    if row_count % 1_000_000 < len(chunk):
                        print(f"Indexed {row_count:,} target rows; {signature_count:,} keys", flush=True)

        print(f"Sorting {signature_count:,} blocking keys on disk", flush=True)
        raw_keys = np.memmap(key_temp, dtype="<u8", mode="r", shape=(signature_count,))
        raw_docs = np.memmap(doc_temp, dtype="<u4", mode="r", shape=(signature_count,))
        sorted_keys = np.lib.format.open_memmap(
            self.index_dir / "keys.npy", mode="w+", dtype="<u8", shape=(signature_count,)
        )
        sorted_docs = np.lib.format.open_memmap(
            self.index_dir / "docs.npy", mode="w+", dtype="<u4", shape=(signature_count,)
        )
        parts_dir = self.index_dir / "sort_parts"
        parts_dir.mkdir(exist_ok=True)
        for start in range(0, signature_count, 2_000_000):
            stop = min(start + 2_000_000, signature_count)
            table = pa.table({
                "key": pa.array(np.array(raw_keys[start:stop], copy=True)),
                "doc": pa.array(np.array(raw_docs[start:stop], copy=True)),
            })
            pq.write_table(
                table, parts_dir / f"part_{start:012d}.parquet", compression="snappy"
            )
            del table
            if (start // 2_000_000 + 1) % 20 == 0:
                print(f"Prepared {stop:,}/{signature_count:,} keys for sort", flush=True)
        del raw_keys, raw_docs
        gc.collect()
        temp_dir = self.index_dir / "sort_temp"
        temp_dir.mkdir(exist_ok=True)
        parquet_glob = str(parts_dir / "*.parquet").replace("\\", "/")
        sorted_parquet = self.index_dir / "keys.sorted.parquet"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("sort_external.py")),
                parquet_glob,
                str(sorted_parquet),
                str(temp_dir),
            ],
            check=True,
        )
        batch_reader = pq.ParquetFile(sorted_parquet).iter_batches(
            batch_size=500_000, columns=["key", "doc"]
        )
        written = 0
        for batch in batch_reader:
            count = batch.num_rows
            sorted_keys[written:written + count] = batch.column(0).to_numpy(
                zero_copy_only=False
            )
            sorted_docs[written:written + count] = batch.column(1).to_numpy(
                zero_copy_only=False
            )
            written += count
            if written % 20_000_000 < count:
                print(f"Sorted {written:,}/{signature_count:,} keys", flush=True)
        if written != signature_count:
            raise ValueError(f"External sort returned {written} of {signature_count} keys")
        sorted_keys.flush()
        sorted_docs.flush()
        del batch_reader, sorted_keys, sorted_docs
        gc.collect()
        for part in parts_dir.glob("*.parquet"):
            part.unlink()
        sorted_parquet.unlink(missing_ok=True)
        key_temp.unlink(missing_ok=True)
        doc_temp.unlink(missing_ok=True)
        metadata = {
            "version": 2, "sources": expected_sources, "target_rows": row_count,
            "signature_rows": signature_count,
        }
        with self._metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

    def _take(self, doc_ids: np.ndarray) -> pd.DataFrame:
        if len(doc_ids) == 0:
            return pd.DataFrame(columns=_ARROW_COLUMNS)
        taken = self._target_table.take(pa.array(doc_ids.astype(np.int64), type=pa.int64()))
        return taken.to_pandas().reset_index(drop=True)

    def close(self) -> None:
        """Release memory maps, allowing immediate cleanup on Windows."""
        self._target_table = None
        self._arrow_reader = None
        self._arrow_source.close()
        self.keys = None
        self.docs = None
        self.country = None
        gc.collect()

    def query(
        self,
        reference_chunk: pd.DataFrame,
        max_candidates: int = 40,
        expanded_query: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate ordered pairs and unique target rows for one Source 1 chunk."""
        if list(reference_chunk.columns) != SOURCE_COLUMNS:
            absent = sorted(set(SOURCE_COLUMNS) - set(reference_chunk.columns))
            if absent:
                raise ValueError(f"reference_chunk is missing columns: {absent}")
            reference_chunk = reference_chunk[SOURCE_COLUMNS]
        if max_candidates < 0:
            raise ValueError("max_candidates must be nonnegative")
        if reference_chunk.empty or max_candidates == 0:
            return pd.DataFrame(columns=PAIR_COLUMNS), pd.DataFrame(columns=SOURCE_COLUMNS)
        refs = reference_chunk.reset_index(drop=True)
        ref_names = [normalize_text(value) for value in refs["business_name"]]
        ref_addresses = [normalize_text(value) for value in refs["business_address"]]
        ref_countries = np.fromiter(
            (_country_code(normalize_country(value)) for value in refs["country"]),
            dtype="<u4", count=len(refs),
        )

        requests: list[tuple[int, str]] = []
        keys: list[int] = []
        for ref_pos, (name, address) in enumerate(zip(ref_names, ref_addresses)):
            for key, route in _signatures(name, address, expanded=expanded_query):
                requests.append((ref_pos, route))
                keys.append(key)
        if not keys:
            return pd.DataFrame(columns=PAIR_COLUMNS), pd.DataFrame(columns=SOURCE_COLUMNS)
        query_keys = np.asarray(keys, dtype="<u8")
        starts = np.searchsorted(self.keys, query_keys, side="left")
        ends = np.searchsorted(self.keys, query_keys, side="right")
        states: list[dict[int, list]] = [{} for _ in range(len(refs))]

        for (ref_pos, route), start, end in zip(requests, starts, ends):
            group_size = int(end - start)
            if group_size == 0 or group_size > 20_000:
                continue
            docs = self.docs[start:end]
            country = ref_countries[ref_pos]
            if country:
                doc_countries = self.country[docs]
                docs = docs[(doc_countries == country) | (doc_countries == 0)]
            if len(docs) > _ROUTE_CAPS[route]:
                continue
            weight = _ROUTE_WEIGHTS[route] * (1.0 + 5.0 / math.log2(len(docs) + 2.0))
            state = states[ref_pos]
            for doc in docs:
                position = int(doc)
                found = state.get(position)
                if found is None:
                    state[position] = [weight, {route}]
                else:
                    found[0] += weight
                    found[1].add(route)

        preliminary_limit = max(400, max_candidates * 8)
        shortlisted: list[list[tuple[int, list]]] = []
        for state in states:
            ordered = sorted(state.items(), key=lambda item: (-item[1][0], item[0]))[:preliminary_limit]
            shortlisted.append(ordered)
        all_docs = np.fromiter(
            (doc for rows in shortlisted for doc, _ in rows), dtype="<u4"
        )
        if len(all_docs) == 0:
            self.last_stats = {"reference_rows": len(refs), "preliminary_pairs": 0, "candidate_pairs": 0}
            return pd.DataFrame(columns=PAIR_COLUMNS), pd.DataFrame(columns=SOURCE_COLUMNS)
        unique_docs = np.unique(all_docs)
        target_rows = self._take(unique_docs)
        by_doc = {int(doc): pos for pos, doc in enumerate(unique_docs)}
        target_ids = target_rows["entity_id"].to_numpy()
        target_names = target_rows["normalized_name"].to_numpy()
        target_addresses = target_rows["normalized_address"].to_numpy()

        pairs: list[tuple[str, str, float, str]] = []
        selected_docs: set[int] = set()
        source_ids = refs["entity_id"].to_numpy()
        for ref_pos, rows in enumerate(shortlisted):
            ranked: list[tuple[float, int, str, float, float, float]] = []
            name, address = ref_names[ref_pos], ref_addresses[ref_pos]
            for doc, (key_score, routes) in rows:
                target_pos = by_doc[doc]
                name_sim = _similarity(name, target_names[target_pos])
                address_sim = _similarity(address, target_addresses[target_pos])
                evidence = min(1.0, key_score / 8.0)
                score = 0.43 * name_sim + 0.43 * address_sim + 0.14 * evidence
                route_text = "|".join(sorted(routes, key=_ROUTE_ORDER.__getitem__))
                ranked.append((score, doc, route_text, name_sim, address_sim, key_score))
            ranked.sort(key=lambda item: (-item[0], -len(item[2].split("|")), item[1]))
            chosen: dict[int, tuple[float, int, str, float, float, float]] = {}
            quotas = (
                (0.35, lambda item: item[0]),
                (0.25, lambda item: 0.8 * item[3] + 0.2 * min(item[5] / 8.0, 1.0)),
                (0.25, lambda item: 0.8 * item[4] + 0.2 * min(item[5] / 8.0, 1.0)),
                (0.15, lambda item: item[5]),
            )
            for fraction, criterion in quotas:
                budget = max(1, round(max_candidates * fraction))
                for item in sorted(ranked, key=lambda item: (-criterion(item), item[1]))[:budget]:
                    chosen[item[1]] = item
            for item in ranked:
                if len(chosen) >= max_candidates:
                    break
                chosen[item[1]] = item
            final_rows = sorted(
                chosen.values(), key=lambda item: (-item[0], -len(item[2].split("|")), item[1])
            )[:max_candidates]
            for score, doc, routes, _, _, _ in final_rows:
                target_pos = by_doc[doc]
                pairs.append((source_ids[ref_pos], target_ids[target_pos], round(score, 7), routes))
                selected_docs.add(doc)

        pairs_frame = pd.DataFrame(pairs, columns=PAIR_COLUMNS)
        # Preserve the order of first appearance in pairs; the feature builder
        # only needs a unique record map, while pair order follows Source 1.
        ordered_selected = list(dict.fromkeys(doc for rows in shortlisted for doc, _ in rows if doc in selected_docs))
        selected_positions = [by_doc[doc] for doc in ordered_selected]
        subset = target_rows.iloc[selected_positions][SOURCE_COLUMNS].reset_index(drop=True)
        self.last_stats = {
            "reference_rows": len(refs),
            "preliminary_pairs": sum(map(len, shortlisted)),
            "candidate_pairs": len(pairs_frame),
            "unique_targets": len(subset),
        }
        return pairs_frame, subset


def generate_candidates(
    reference: pd.DataFrame,
    target: pd.DataFrame,
    topk_name: int = 60,
    topk_address: int = 40,
    topk_combined: int = 40,
    max_candidates: int = 160,
) -> pd.DataFrame:
    """Compatibility wrapper for small in-memory examples.

    At challenge scale use :class:`DiskCandidateIndex` once per target split
    and query it in Source 1 chunks.  The ``topk_*`` arguments are accepted to
    retain the original call signature; retrieval is controlled by the key
    routes and ``max_candidates``.
    """
    _ = (topk_name, topk_address, topk_combined)
    if not set(SOURCE_COLUMNS).issubset(reference.columns) or not set(SOURCE_COLUMNS).issubset(target.columns):
        raise ValueError(f"Both inputs must contain {SOURCE_COLUMNS}")
    if reference.empty or target.empty or max_candidates == 0:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    with tempfile.TemporaryDirectory(prefix="er-candidates-") as temporary:
        folder = Path(temporary)
        target_path = folder / "target.tsv"
        target[SOURCE_COLUMNS].to_csv(target_path, sep="\t", index=False)
        index = DiskCandidateIndex([target_path], folder / "index")
        pairs, _ = index.query(reference[SOURCE_COLUMNS], max_candidates=max_candidates)
        index.close()
        return pairs

