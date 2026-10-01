"""Low-memory sampling and output helpers for multi-million-row TSVs."""

from __future__ import annotations

import csv
from pathlib import Path
import random
import sqlite3

import pandas as pd


SOURCE_COLUMNS = ["entity_id", "business_name", "business_address", "country"]


def sample_reference(path: Path, sample_size: int, seed: int = 2026) -> pd.DataFrame:
    """Uniform reservoir sample; never hold the full Source 1 file in memory."""
    rng = random.Random(seed)
    reservoir: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != SOURCE_COLUMNS:
            raise ValueError(f"Unexpected Source 1 header in {path}")
        for seen, row in enumerate(reader, start=1):
            if seen <= sample_size:
                reservoir.append(row)
            else:
                position = rng.randrange(seen)
                if position < sample_size:
                    reservoir[position] = row
    return pd.DataFrame(reservoir, columns=SOURCE_COLUMNS).fillna("")


def sampled_truth(path: Path, selected_ids: set[str]) -> dict[str, set[str]]:
    """Read the whole ground-truth file once but retain only sampled entities."""
    result: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["source1_entity_id", "matched_entity_ids"]:
            raise ValueError(f"Unexpected ground truth header in {path}")
        for row in reader:
            source_id = row["source1_entity_id"]
            if source_id in selected_ids:
                result[source_id] = set(filter(None, row["matched_entity_ids"].split(",")))
    if set(result) != selected_ids:
        raise ValueError("Sampled Source 1 IDs missing in ground truth")
    return result


def source_chunks(path: Path, chunk_size: int):
    for frame in pd.read_csv(
        path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        chunksize=chunk_size,
        encoding="utf-8",
    ):
        if list(frame.columns) != SOURCE_COLUMNS:
            raise ValueError(f"Unexpected source columns in {path}")
        yield frame.reset_index(drop=True)


def list_writer(path: Path, header: list[str]):
    """Return a file handle and CSV writer; caller closes the handle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8", newline="")
    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    return handle, writer


def write_candidate_chunk(writer, reference: pd.DataFrame, candidates: pd.DataFrame) -> None:
    lists = candidates.groupby("source1_entity_id", sort=False)["candidate_entity_id"].agg(list)
    for entity_id in reference["entity_id"]:
        writer.writerow([entity_id, ",".join(dict.fromkeys(lists.get(entity_id, [])))])


def write_match_chunk(
    writer,
    reference: pd.DataFrame,
    candidates: pd.DataFrame,
    probabilities,
    threshold: float,
) -> int:
    selected = candidates.loc[probabilities >= threshold]
    lists = selected.groupby("source1_entity_id", sort=False)["candidate_entity_id"].agg(list)
    for entity_id in reference["entity_id"]:
        writer.writerow([entity_id, ",".join(dict.fromkeys(lists.get(entity_id, [])))])
    return len(selected)


class UniqueTargetSink:
    """Keep the highest-probability Source 1 assignment for each target on disk."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        if path.exists():
            path.unlink()
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=OFF")
        self.connection.execute("PRAGMA synchronous=OFF")
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute("CREATE TABLE IF NOT EXISTS source1 (entity_id TEXT PRIMARY KEY)")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS best ("
            "target_id TEXT PRIMARY KEY, source1_id TEXT NOT NULL, probability REAL NOT NULL)"
        )
        self.connection.commit()

    def add(self, reference: pd.DataFrame, candidates: pd.DataFrame, probabilities, threshold: float):
        selected = candidates.loc[probabilities >= threshold]
        scores = probabilities[probabilities >= threshold]
        with self.connection:
            self.connection.executemany(
                "INSERT OR IGNORE INTO source1(entity_id) VALUES (?)",
                ((entity_id,) for entity_id in reference["entity_id"]),
            )
            self.connection.executemany(
                "INSERT INTO best(target_id, source1_id, probability) VALUES (?, ?, ?) "
                "ON CONFLICT(target_id) DO UPDATE SET "
                "source1_id=excluded.source1_id, probability=excluded.probability "
                "WHERE excluded.probability > best.probability",
                (
                    (target_id, source_id, float(probability))
                    for (source_id, target_id), probability in zip(
                        selected[["source1_entity_id", "candidate_entity_id"]].itertuples(
                            index=False, name=None
                        ),
                        scores,
                    )
                ),
            )

    def write_matches(self, path: Path) -> int:
        self.connection.execute("CREATE INDEX IF NOT EXISTS best_source1 ON best(source1_id)")
        self.connection.commit()
        handle, writer = list_writer(path, ["source1_entity_id", "matched_entity_ids"])
        try:
            cursor = self.connection.execute(
                "SELECT s.entity_id, COALESCE(GROUP_CONCAT(b.target_id, ','), '') "
                "FROM source1 s LEFT JOIN best b ON b.source1_id=s.entity_id "
                "GROUP BY s.entity_id ORDER BY s.entity_id"
            )
            for row in cursor:
                writer.writerow(row)
        finally:
            handle.close()
        return int(self.connection.execute("SELECT COUNT(*) FROM best").fetchone()[0])

    def close(self):
        self.connection.close()

