"""Compute reproducible, exploratory light-curve features and store them in DuckDB.

Run: python -m src.features [--normalize] [--detrend-window 101]
A candidate dip is not a confirmed planetary transit. Periods are not inferred.
"""
import argparse
import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.prepare import DEFAULT_DATABASE, PreparationOptions, prepare_curve

FEATURE_VERSION = "1.0"


def calculate_features(curve, threshold_sigma=3.0):
    """Summarize prepared flux; gaps break runs and lag-one pairs.

    The threshold is median - threshold_sigma * (1.4826 * MAD). When
    MAD is zero or effectively zero, threshold-based features are undefined.
    Dip depth is median minus minimum, in prepared-flux units.
    """
    if not math.isfinite(threshold_sigma) or threshold_sigma <= 0:
        raise ValueError("threshold_sigma must be finite and positive")
    values = curve.data["prepared_flux"].to_numpy(dtype=float)
    finite = np.isfinite(values)
    x = pd.Series(values[finite], dtype=float)
    result = {"valid_count": int(finite.sum()), "median_flux": None, "std_flux": None,
              "mad_flux": None, "min_flux": None, "q05_flux": None, "skewness": None,
              "dip_threshold": None, "below_threshold_count": None,
              "longest_below_threshold_run": None, "dip_depth": None, "lag1_autocorrelation": None}
    if x.empty:
        return result
    median = float(x.median())
    mad = float((x - median).abs().median())
    result.update(median_flux=median, std_flux=float(x.std(ddof=1)) if len(x) > 1 else None,
                  mad_flux=mad, min_flux=float(x.min()), q05_flux=float(x.quantile(.05)),
                  dip_depth=float(median - x.min()))
    skew = x.skew() if len(x) >= 3 else np.nan
    result["skewness"] = float(skew) if np.isfinite(skew) else None
    robust_scale = 1.4826 * mad
    if robust_scale > np.finfo(float).eps * max(1.0, abs(median)):
        threshold = median - threshold_sigma * robust_scale
        below = finite & (values < threshold)
        longest = current = 0
        for flag in below:
            current = current + 1 if flag else 0
            longest = max(longest, current)
        result.update(dip_threshold=float(threshold), below_threshold_count=int(below.sum()),
                      longest_below_threshold_run=longest)
    pairs = finite[:-1] & finite[1:]
    a, b = values[:-1][pairs], values[1:][pairs]
    if len(a) >= 2 and np.std(a) > 0 and np.std(b) > 0:
        corr = np.corrcoef(a, b)[0, 1]
        if np.isfinite(corr):
            result["lag1_autocorrelation"] = float(corr)
    return result


def build_features(database: Path, options: PreparationOptions, threshold_sigma: float = 3.0):
    if not math.isfinite(threshold_sigma) or threshold_sigma <= 0:
        raise ValueError("threshold_sigma must be finite and positive")
    if not Path(database).is_file():
        raise FileNotFoundError(database)
    settings = json.dumps({"interpolate": options.interpolate, "detrend_window": options.detrend_window,
                           "normalize": options.normalize, "threshold_sigma": threshold_sigma}, sort_keys=True)
    records = []
    with duckdb.connect(str(database)) as con:
        for split in ("train", "test"):
            cursor = con.cursor()
            cursor.execute(f'SELECT * FROM "raw_{split}" ORDER BY source_row')
            while True:
                batch = cursor.fetch_df_chunk(4)
                if batch.empty:
                    break
                for _, row in batch.iterrows():
                    curve = prepare_curve(row, split, options)
                    records.append({"star_id": row["star_id"], "split": split, "label": int(row["LABEL"]),
                                    "source_file": row["source_file"], "source_row": int(row["source_row"]),
                                    "feature_version": FEATURE_VERSION, "preprocessing_settings": settings,
                                    "invalid_count": curve.metadata["invalid_count"],
                                    "interpolated_count": curve.metadata["interpolated_count"],
                                    **calculate_features(curve, threshold_sigma)})
            cursor.close()
        if not records:
            raise ValueError("No input rows found")
        frame = pd.DataFrame(records)
        if frame.duplicated(["split", "star_id"]).any():
            raise ValueError("Duplicate star IDs in a split")
        con.register("feature_results", frame)
        try:
            con.execute("CREATE OR REPLACE TABLE analysis_features AS SELECT * FROM feature_results")
        finally:
            con.unregister("feature_results")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--interpolate", action="store_true")
    parser.add_argument("--detrend-window", type=int)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--threshold-sigma", type=float, default=3.0)
    args = parser.parse_args()
    options = PreparationOptions(args.interpolate, args.detrend_window, args.normalize)
    count = build_features(args.database, options, args.threshold_sigma)
    print(f"Wrote {count:,} rows to analysis_features in {args.database}")


if __name__ == "__main__":
    main()
