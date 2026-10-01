"""Challenge TSV input, output, and schema validation."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


SOURCE_COLUMNS = ["entity_id", "business_name", "business_address", "country"]
MATCH_COLUMNS = ["source1_entity_id", "matched_entity_ids"]
CANDIDATE_COLUMNS = ["source1_entity_id", "candidate_entity_ids"]


def find_dataset_root(resource_dir: Path) -> Path:
    options = [resource_dir / "dataset", resource_dir]
    for option in options:
        if (option / "train" / "train_source1.tsv").is_file():
            return option
    raise FileNotFoundError(
        f"Cannot locate dataset/train/train_source1.tsv below {resource_dir}"
    )


def read_sources(dataset_root: Path, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return deduplicated S1 reference and combined S2+S3 target records."""
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    frames = []
    for number in (1, 2, 3):
        path = dataset_root / split / f"{split}_source{number}.tsv"
        frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        if list(frame.columns) != SOURCE_COLUMNS:
            raise ValueError(f"Unexpected columns in {path}: {list(frame.columns)}")
        if frame["entity_id"].duplicated().any():
            raise ValueError(f"Duplicate entity_id in {path}")
        if not frame["entity_id"].str.startswith(f"S{number}-").all():
            raise ValueError(f"Unexpected ID prefix in {path}")
        frames.append(frame)
    target = pd.concat(frames[1:], ignore_index=True)
    if target["entity_id"].duplicated().any():
        raise ValueError(f"Duplicate S2/S3 entity_id in {split} split")
    return frames[0], target


def read_truth(dataset_root: Path) -> dict[str, set[str]]:
    path = dataset_root / "train" / "train_ground_truth.tsv"
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if list(frame.columns) != MATCH_COLUMNS:
        raise ValueError(f"Unexpected columns in {path}: {list(frame.columns)}")
    if frame["source1_entity_id"].duplicated().any():
        raise ValueError("Duplicate Source 1 IDs in training ground truth")
    return {
        source_id: set(filter(None, (part.strip() for part in matched.split(","))))
        for source_id, matched in frame[MATCH_COLUMNS].itertuples(index=False, name=None)
    }


def _write_lists(path: Path, header: list[str], ids: list[str], by_source: dict[str, list[str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        for source_id in ids:
            writer.writerow([source_id, ",".join(dict.fromkeys(by_source.get(source_id, [])))])


def write_outputs(
    output_dir: Path,
    reference: pd.DataFrame,
    candidates: pd.DataFrame,
    probabilities,
    threshold: float,
    unique_targets: bool = False,
) -> tuple[Path, Path]:
    if len(candidates) != len(probabilities):
        raise ValueError("Candidate and probability rows must align")
    source_ids = reference["entity_id"].astype(str).tolist()
    selected = probabilities >= threshold
    if unique_targets and len(candidates):
        best = pd.DataFrame(
            {
                "target": candidates["candidate_entity_id"].to_numpy(),
                "probability": probabilities,
                "position": range(len(candidates)),
            }
        ).sort_values(
            ["target", "probability", "position"],
            ascending=[True, False, True],
            kind="stable",
        ).drop_duplicates("target")
        keep = set(best["position"].to_numpy())
        selected = [bool(value and index in keep) for index, value in enumerate(selected)]
    candidate_lists: dict[str, list[str]] = {entity_id: [] for entity_id in source_ids}
    matched_lists: dict[str, list[str]] = {entity_id: [] for entity_id in source_ids}
    for index, (source_id, target_id) in enumerate(
        candidates[["source1_entity_id", "candidate_entity_id"]].itertuples(
            index=False, name=None
        )
    ):
        candidate_lists[source_id].append(target_id)
        if selected[index]:
            matched_lists[source_id].append(target_id)
    matching = output_dir / "matching_results.tsv"
    candidate = output_dir / "candidate_pairs.tsv"
    _write_lists(matching, MATCH_COLUMNS, source_ids, matched_lists)
    _write_lists(candidate, CANDIDATE_COLUMNS, source_ids, candidate_lists)
    return matching, candidate


def validate_outputs(
    matching_path: Path, candidate_path: Path, reference: pd.DataFrame, target: pd.DataFrame
) -> None:
    """Fail on every format/ID rule stated in the problem PDF."""
    expected_sources = set(reference["entity_id"])
    valid_targets = set(target["entity_id"])
    parsed = []
    for path, header in ((matching_path, MATCH_COLUMNS), (candidate_path, CANDIDATE_COLUMNS)):
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle, delimiter="\t"))
        if not rows or rows[0] != header:
            raise ValueError(f"Wrong header in {path}")
        if any(len(row) != 2 for row in rows[1:]):
            raise ValueError(f"Expected two tab-separated fields on every row of {path}")
        source_ids = [row[0] for row in rows[1:]]
        if len(source_ids) != len(expected_sources) or set(source_ids) != expected_sources:
            raise ValueError(f"Missing, extra, or repeated Source 1 ID in {path}")
        mapping = {}
        for source_id, joined in rows[1:]:
            target_ids = joined.split(",") if joined else []
            if len(set(target_ids)) != len(target_ids):
                raise ValueError(f"Duplicate target ID for {source_id} in {path}")
            if any(target_id not in valid_targets for target_id in target_ids):
                raise ValueError(f"Unknown or invalid target ID for {source_id} in {path}")
            mapping[source_id] = set(target_ids)
        parsed.append(mapping)
    matches, candidate_pairs = parsed
    for source_id in expected_sources:
        if not matches[source_id].issubset(candidate_pairs[source_id]):
            raise ValueError(f"Final match absent from candidate set for {source_id}")

