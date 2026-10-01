"""Low-memory validator for the challenge's two multi-million-row TSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sqlite3


def _ids(joined: str, label: str) -> set[str]:
    if not joined:
        return set()
    values = joined.split(",")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate target ID in {label}")
    if any(not value.startswith(("S2-", "S3-")) for value in values):
        raise ValueError(f"Invalid target prefix in {label}")
    return set(values)


def validate(test_source1: Path, matching: Path, candidate: Path, scratch_db: Path) -> dict:
    """Validate rows, IDs, and match/candidate subset with SQLite disk storage."""
    if scratch_db.exists():
        scratch_db.unlink()
    connection = sqlite3.connect(scratch_db)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("CREATE TABLE candidates (source_id TEXT PRIMARY KEY, ids TEXT NOT NULL)")
    entity_count = candidate_count = match_count = 0
    with test_source1.open("r", encoding="utf-8", newline="") as source_handle, \
            candidate.open("r", encoding="utf-8", newline="") as candidate_handle:
        source_reader = csv.reader(source_handle, delimiter="\t")
        candidate_reader = csv.reader(candidate_handle, delimiter="\t")
        if next(source_reader) != ["entity_id", "business_name", "business_address", "country"]:
            raise ValueError("Unexpected test Source 1 header")
        if next(candidate_reader) != ["source1_entity_id", "candidate_entity_ids"]:
            raise ValueError("Unexpected candidate header")
        while True:
            source_row = next(source_reader, None)
            candidate_row = next(candidate_reader, None)
            if source_row is None and candidate_row is None:
                break
            if source_row is None or candidate_row is None:
                raise ValueError("Candidate row count differs from test Source 1")
            if len(source_row) != 4 or len(candidate_row) != 2:
                raise ValueError("Malformed test or candidate row")
            if source_row[0] != candidate_row[0]:
                raise ValueError("Candidate Source 1 IDs differ from test input order")
            ids = _ids(candidate_row[1], source_row[0])
            connection.execute(
                "INSERT INTO candidates(source_id, ids) VALUES (?, ?)",
                (source_row[0], candidate_row[1]),
            )
            entity_count += 1
            candidate_count += len(ids)
            if entity_count % 50_000 == 0:
                connection.commit()
    connection.commit()
    seen = set()
    with matching.open("r", encoding="utf-8", newline="") as match_handle:
        match_reader = csv.reader(match_handle, delimiter="\t")
        if next(match_reader) != ["source1_entity_id", "matched_entity_ids"]:
            raise ValueError("Unexpected matching header")
        for row in match_reader:
            if len(row) != 2:
                raise ValueError("Malformed matching row")
            source_id, joined = row
            if source_id in seen:
                raise ValueError(f"Repeated matching row for {source_id}")
            seen.add(source_id)
            found = connection.execute(
                "SELECT ids FROM candidates WHERE source_id=?", (source_id,)
            ).fetchone()
            if found is None:
                raise ValueError(f"Unknown Source 1 ID in matching output: {source_id}")
            selected = _ids(joined, source_id)
            allowed = _ids(found[0], source_id)
            if not selected.issubset(allowed):
                raise ValueError(f"Matched target absent from candidates for {source_id}")
            match_count += len(selected)
    if len(seen) != entity_count:
        raise ValueError("Missing matching rows")
    connection.close()
    return {
        "status": "PASS",
        "source1_entities": entity_count,
        "candidate_pairs": candidate_count,
        "predicted_pairs": match_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-source1", required=True, type=Path)
    parser.add_argument("--matching", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--scratch-db", required=True, type=Path)
    args = parser.parse_args()
    print(validate(args.test_source1, args.matching, args.candidate, args.scratch_db))


if __name__ == "__main__":
    main()

