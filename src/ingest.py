"""Validate and load the original Kaggle light curves into DuckDB.

Run from anywhere with: python src/ingest.py
"""

import argparse
import csv
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["LABEL", *(f"FLUX.{i}" for i in range(1, 3198))]
SOURCES = {"train": "exoTrain.csv", "test": "exoTest.csv"}


def load_file(connection, path: Path, split: str, chunk_size: int = 256) -> int:
    """Replace one raw table, preserving CSV row order in explicit identifiers."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        header = next(csv.reader(source), [])
    if header != COLUMNS:
        raise ValueError(f"{path.name}: unexpected column names or order")

    table = f"raw_{split}"  # split is selected internally from SOURCES
    connection.execute(f'DROP TABLE IF EXISTS "{table}"')
    offset = 0
    for chunk in pd.read_csv(path, chunksize=chunk_size, dtype=str, keep_default_na=False):
        numeric = chunk.apply(pd.to_numeric, errors="coerce")
        if not numeric["LABEL"].isin([1, 2]).all():
            raise ValueError(f"{path.name}: missing or invalid label in rows after {offset}")
        if not np.isfinite(numeric.iloc[:, 1:].to_numpy(dtype=float)).all():
            raise ValueError(f"{path.name}: missing, nonnumeric, or non-finite flux after row {offset}")
        numeric["LABEL"] = numeric["LABEL"].astype("int64")
        numeric.iloc[:, 1:] = numeric.iloc[:, 1:].astype("float64")
        positions = np.arange(offset + 1, offset + len(numeric) + 1)
        metadata = pd.DataFrame({"star_id": [f"{split}_{i:06d}" for i in positions],
                                 "source_file": path.name, "source_row": positions},
                                index=numeric.index)
        numeric = pd.concat([metadata, numeric], axis=1)
        connection.register("input_chunk", numeric)
        try:
            if offset == 0:
                connection.execute(f'CREATE TABLE "{table}" AS SELECT * FROM input_chunk')
            else:
                connection.execute(f'INSERT INTO "{table}" SELECT * FROM input_chunk')
        finally:
            connection.unregister("input_chunk")
        offset += len(numeric)
    if not offset:
        raise ValueError(f"{path.name}: no data rows")
    return offset


def ingest(raw_dir: Path, database: Path) -> dict[str, int]:
    """Atomically replace both tables; leave existing tables intact on failure."""
    for name in SOURCES.values():
        if not (raw_dir / name).is_file():
            raise FileNotFoundError(f"Missing input file: {raw_dir / name}")
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(database))
    try:
        connection.execute("BEGIN TRANSACTION")
        try:
            counts = {split: load_file(connection, raw_dir / name, split)
                      for split, name in SOURCES.items()}
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        return counts
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--database", type=Path, default=ROOT / "data" / "processed" / "exoplanets.duckdb")
    args = parser.parse_args()
    counts = ingest(args.raw_dir, args.database)
    for split, count in counts.items():
        print(f"raw_{split}: {count:,} rows")
    print(f"Database: {args.database}")


if __name__ == "__main__":
    main()
