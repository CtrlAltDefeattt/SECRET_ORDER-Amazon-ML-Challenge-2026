"""Sort blocking keys with DuckDB when available, otherwise NumPy disk runs."""
from __future__ import annotations

import gc
import glob
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DTYPE = np.dtype([("key", "<u8"), ("doc", "<u4")])


def _new_run(path: Path, count: int) -> np.memmap:
    return np.memmap(path, mode="w+", dtype=DTYPE, shape=(count,))


def _merge(first: Path, second: Path, output: Path, block: int = 500_000) -> None:
    left = np.memmap(first, mode="r", dtype=DTYPE)
    right = np.memmap(second, mode="r", dtype=DTYPE)
    result = _new_run(output, len(left) + len(right))
    i = j = written = 0
    while i < len(left) and j < len(right):
        a = left[i:min(i + block, len(left))]
        b = right[j:min(j + block, len(right))]
        if a["key"][-1] < b["key"][0]:
            result[written:written + len(a)] = a
            i += len(a)
            written += len(a)
            continue
        if b["key"][-1] < a["key"][0]:
            result[written:written + len(b)] = b
            j += len(b)
            written += len(b)
            continue
        boundary = min(int(a["key"][-1]), int(b["key"][-1]))
        na = int(np.searchsorted(a["key"], boundary, side="right"))
        nb = int(np.searchsorted(b["key"], boundary, side="right"))
        segment = np.concatenate((a[:na], b[:nb]))
        order = np.argsort(segment["key"], kind="stable")
        result[written:written + len(segment)] = segment[order]
        written += len(segment)
        i += na
        j += nb
    for source, pos in ((left, i), (right, j)):
        while pos < len(source):
            end = min(pos + block, len(source))
            result[written:written + end - pos] = source[pos:end]
            written += end - pos
            pos = end
    if written != len(result):
        raise RuntimeError(f"Merge wrote {written} of {len(result)} records")
    result.flush()
    a = b = source = None
    del left, right, result
    gc.collect()
    first.unlink()
    second.unlink()


def _numpy_sort(input_glob: str, output_path: str, temp_dir: str) -> None:
    folder = Path(temp_dir)
    folder.mkdir(parents=True, exist_ok=True)
    runs: list[Path] = []
    for number, source in enumerate(sorted(glob.glob(input_glob))):
        table = pq.read_table(source, columns=["key", "doc"])
        keys = table.column("key").to_numpy()
        docs = table.column("doc").to_numpy()
        order = np.argsort(keys, kind="stable")
        path = folder / f"run_0_{number:04d}.bin"
        run = _new_run(path, len(keys))
        run["key"] = keys[order]
        run["doc"] = docs[order]
        run.flush()
        del run, keys, docs, order, table
        runs.append(path)
        if (number + 1) % 20 == 0:
            print(f"Prepared {number + 1} sorted runs", flush=True)
    if not runs:
        raise RuntimeError("No blocking-key input parts found")
    stage = 0
    while len(runs) > 1:
        following: list[Path] = []
        for number in range(0, len(runs), 2):
            if number + 1 == len(runs):
                following.append(runs[number])
            else:
                output = folder / f"run_{stage + 1}_{number // 2:04d}.bin"
                _merge(runs[number], runs[number + 1], output)
                following.append(output)
        runs = following
        stage += 1
        print(f"Merge stage {stage}: {len(runs)} runs remain", flush=True)
    final = np.memmap(runs[0], mode="r", dtype=DTYPE)
    writer = pq.ParquetWriter(output_path, pa.schema([
        ("key", pa.uint64()), ("doc", pa.uint32())
    ]), compression="zstd")
    try:
        for start in range(0, len(final), 500_000):
            stop = min(start + 500_000, len(final))
            writer.write_table(pa.table({
                "key": pa.array(final["key"][start:stop]),
                "doc": pa.array(final["doc"][start:stop]),
            }))
    finally:
        writer.close()
    del final
    runs[0].unlink()
    print("NumPy external sort complete", flush=True)


def _duckdb_sort(input_glob: str, output_path: str, temp_dir: str) -> bool:
    try:
        import duckdb
    except ImportError:
        return False
    literal = lambda path: "'" + path.replace("\\", "/").replace("'", "''") + "'"
    connection = duckdb.connect(database=":memory:", config={
        "memory_limit": "512MB", "threads": "2", "temp_directory": temp_dir,
    })
    sql = (
        "COPY (SELECT key, doc FROM read_parquet(" + literal(input_glob) + ") "
        "ORDER BY key, doc) TO " + literal(output_path)
        + " (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    connection.execute(sql)
    connection.close()
    return True


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("Usage: sort_external.py PART_GLOB SORTED_PARQUET TEMP_DIR")
    if not _duckdb_sort(*sys.argv[1:]):
        print("DuckDB unavailable; using NumPy external sort", flush=True)
        _numpy_sort(*sys.argv[1:])


if __name__ == "__main__":
    main()

