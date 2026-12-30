"""Read-only access to dashboard summaries and derived features."""
from pathlib import Path
import duckdb
from src.prepare import DEFAULT_DATABASE


def read_features(database: Path = DEFAULT_DATABASE):
    if not Path(database).is_file():
        raise FileNotFoundError(f"Database not found: {database}. Run python src/ingest.py first.")
    with duckdb.connect(str(database), read_only=True) as con:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "analysis_features" not in tables:
            raise ValueError("Feature table not found. Run python -m src.features first.")
        return con.execute("SELECT * FROM analysis_features ORDER BY split, source_row").df()
