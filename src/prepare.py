"""Prepare an individual DuckDB light curve for analysis and plotting."""

from dataclasses import dataclass
from pathlib import Path
import re

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = ROOT / "data" / "processed" / "exoplanets.duckdb"


@dataclass(frozen=True)
class PreparationOptions:
    """Transformations are opt-in; rolling window is in observations."""
    interpolate: bool = False
    detrend_window: int | None = None
    normalize: bool = False


@dataclass
class PreparedCurve:
    data: pd.DataFrame
    metadata: dict


def prepare_curve(row: pd.Series, split: str, options: PreparationOptions = PreparationOptions()) -> PreparedCurve:
    """Reshape one wide row and retain raw values and transformation details.

    Interpolation fills interior gaps only. Detrending subtracts a centered rolling
    median. Robust normalization subtracts the median and divides by 1.4826*MAD;
    constant or near-constant curves are centered without division.
    """
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    if options.detrend_window is not None and (options.detrend_window < 3 or options.detrend_window % 2 == 0):
        raise ValueError("detrend_window must be an odd integer of at least 3")
    cols = sorted((c for c in row.index if re.fullmatch(r"FLUX\.[1-9][0-9]*", str(c))),
                  key=lambda c: int(c.split(".")[1]))
    if not cols:
        raise ValueError("No flux columns found")
    indices = [int(c.split(".")[1]) for c in cols]
    if indices != list(range(1, len(cols) + 1)):
        raise ValueError("Flux columns must be consecutive starting at FLUX.1")
    raw = pd.to_numeric(row[cols], errors="coerce").astype(float).reset_index(drop=True)
    valid = pd.Series(np.isfinite(raw.to_numpy()), index=raw.index)
    working = raw.where(valid)
    if options.interpolate:
        working = working.interpolate(method="linear", limit_area="inside")
    interpolated = ~valid & working.notna()
    if options.detrend_window is not None:
        baseline = working.rolling(options.detrend_window, center=True, min_periods=1).median()
        working = working - baseline
    center = scale = None
    scale_applied = False
    if options.normalize:
        center = float(working.median()) if working.notna().any() else None
        if center is not None:
            scale = float(1.4826 * (working - center).abs().median())
            tolerance = np.finfo(float).eps * max(1.0, abs(center))
            working = working - center
            if scale > tolerance:
                working = working / scale
                scale_applied = True
    data = pd.DataFrame({"star_id": row.get("star_id"), "split": split,
                         "observation_index": indices, "raw_flux": raw,
                         "invalid_raw": ~valid, "interpolated": interpolated,
                         "prepared_flux": working})
    metadata = {"label": row.get("LABEL"), "source_file": row.get("source_file"),
                "source_row": row.get("source_row"), "invalid_count": int((~valid).sum()),
                "interpolated_count": int(interpolated.sum()),
                "interpolate": options.interpolate, "detrend_window": options.detrend_window,
                "normalize": options.normalize, "center": center, "robust_scale": scale,
                "scale_applied": scale_applied}
    return PreparedCurve(data, metadata)


def load_curve(star_id: str, split: str, database: Path = DEFAULT_DATABASE,
               options: PreparationOptions = PreparationOptions()) -> PreparedCurve:
    """Read a single identified star from the corresponding raw table."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    if not Path(database).is_file():
        raise FileNotFoundError(f"Database does not exist: {database}")
    with duckdb.connect(str(database), read_only=True) as connection:
        rows = connection.execute(f'SELECT * FROM "raw_{split}" WHERE star_id = ?', [star_id]).df()
    if len(rows) != 1:
        raise ValueError(f"Expected one {split} star with ID {star_id!r}; found {len(rows)}")
    return prepare_curve(rows.iloc[0], split, options)


def fold_curve(data: pd.DataFrame, period: float, epoch: float = 1.0, bins: int = 50):
    """Fold finite prepared readings around an epoch in observation-index units.

    Return points and nonempty phase-bin medians. This assumes equally spaced
    observation indices and does not estimate or validate a physical period.
    """
    if not np.isfinite(period) or period <= 0 or not np.isfinite(epoch):
        raise ValueError("Period must be finite and positive, and epoch must be finite")
    if not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer of at least 2")
    points = data[["observation_index", "prepared_flux"]].copy()
    points = points[np.isfinite(points["observation_index"]) & np.isfinite(points["prepared_flux"])].copy()
    points["phase"] = ((points["observation_index"] - epoch) / period + 0.5) % 1 - 0.5
    points["phase_bin"] = np.minimum(np.floor((points["phase"] + 0.5) * bins).astype(int), bins - 1)
    summary = points.groupby("phase_bin", as_index=False).agg(median_flux=("prepared_flux", "median"), count=("prepared_flux", "size"))
    summary["phase"] = (summary["phase_bin"] + 0.5) / bins - 0.5
    return points, summary
