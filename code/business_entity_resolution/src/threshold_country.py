"""Apply a country-specific probability cutoff to a validated submission.

The saved ``best`` table contains one winning source and probability per target.
This script checks that those scores recreate the selected country's rows at
the original cutoff before writing any changed submission. It only removes
links, preserving candidate membership and global target uniqueness.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sqlite3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True,
                        help="SQLite database containing best(target_id, source1_id, probability)")
    parser.add_argument("--country-source", type=Path, required=True,
                        help="TSV with entity_id identifying the country's Source 1 rows")
    parser.add_argument("--base-threshold", type=float, default=0.63)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.threshold < args.base_threshold:
        parser.error("the new threshold must be at least the baseline threshold")
    if args.output.resolve() == args.baseline.resolve():
        parser.error("output must differ from baseline")

    with args.country_source.open(encoding="utf-8", newline="") as handle:
        country_ids = {row["entity_id"] for row in csv.DictReader(handle, delimiter="\t")}
    matches: dict[str, list[tuple[str, float]]] = {key: [] for key in country_ids}
    conn = sqlite3.connect(f"file:{args.scores.resolve().as_posix()}?mode=ro", uri=True)
    try:
        for target, source, probability in conn.execute(
                "SELECT target_id, source1_id, probability FROM best"):
            if source in matches:
                matches[source].append((target, probability))
    finally:
        conn.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    baseline_mismatches = changed_rows = removed_links = source_rows = 0
    try:
        with args.baseline.open(encoding="utf-8", newline="") as src, \
                temporary.open("w", encoding="utf-8", newline="") as dst:
            reader = csv.DictReader(src, delimiter="\t")
            writer = csv.writer(dst, delimiter="\t", lineterminator="\n")
            writer.writerow(["source1_entity_id", "matched_entity_ids"])
            for row in reader:
                source_id = row["source1_entity_id"]
                original = row["matched_entity_ids"]
                if source_id in matches:
                    prior = set(filter(None, original.split(",")))
                    cached = {target for target, probability in matches[source_id]
                              if probability >= args.base_threshold}
                    if cached != prior:
                        baseline_mismatches += 1
                    kept = [target for target, probability in matches[source_id]
                            if probability >= args.threshold]
                    if set(kept) != prior:
                        changed_rows += 1
                        removed_links += len(prior) - len(kept)
                    writer.writerow([source_id, ",".join(kept)])
                else:
                    writer.writerow([source_id, original])
                source_rows += 1
        if baseline_mismatches:
            raise ValueError(f"saved scores fail to reproduce {baseline_mismatches} baseline rows")
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)

    print(json.dumps({"source1_rows": source_rows, "country_rows": len(country_ids),
                      "changed_rows": changed_rows, "removed_links": removed_links,
                      "baseline_mismatches": baseline_mismatches}, indent=2))


if __name__ == "__main__":
    main()

