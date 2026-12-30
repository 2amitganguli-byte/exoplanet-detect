import numpy as np
import pandas as pd
import pytest

from src.prepare import PreparationOptions, prepare_curve


def row(values):
    return pd.Series({"star_id": "train_000001", "LABEL": 1, **values})


def test_numeric_order_and_raw_preservation():
    curve = prepare_curve(row({"FLUX.3": 3, "FLUX.1": 1, "FLUX.2": 2}), "train")
    assert curve.data.observation_index.tolist() == [1, 2, 3]
    assert curve.data.raw_flux.tolist() == [1, 2, 3]
    assert curve.data.prepared_flux.tolist() == [1, 2, 3]


def test_missing_interpolation_is_interior_only():
    curve = prepare_curve(row({"FLUX.1": None, "FLUX.2": 2, "FLUX.3": "bad", "FLUX.4": 4}), "test", PreparationOptions(interpolate=True))
    assert np.isnan(curve.data.prepared_flux.iloc[0])
    assert curve.data.prepared_flux.iloc[2] == 3
    assert curve.metadata["invalid_count"] == 2
    assert curve.metadata["interpolated_count"] == 1


def test_constant_curve_normalizes_without_division():
    curve = prepare_curve(row({f"FLUX.{i}": 7 for i in range(1, 5)}), "train", PreparationOptions(normalize=True))
    assert curve.data.prepared_flux.tolist() == [0, 0, 0, 0]
    assert not curve.metadata["scale_applied"]


def test_rolling_median_and_validation():
    curve = prepare_curve(row({"FLUX.1": 10, "FLUX.2": 10, "FLUX.3": 5, "FLUX.4": 10, "FLUX.5": 10}), "train", PreparationOptions(detrend_window=3))
    assert curve.data.prepared_flux.iloc[2] == -5
    with pytest.raises(ValueError):
        prepare_curve(row({"FLUX.1": 1, "FLUX.3": 2}), "train")
    with pytest.raises(ValueError):
        prepare_curve(row({"FLUX.1": 1}), "train", PreparationOptions(detrend_window=2))


def test_phase_folding_and_missing_values():
    from src.prepare import fold_curve
    data = pd.DataFrame({"observation_index": [1, 2, 3, 4, 5], "prepared_flux": [-2, 1, 1, 1, -2]})
    points, bins = fold_curve(data, period=4, epoch=1, bins=4)
    assert points.phase.tolist() == [0, 0.25, -0.5, -0.25, 0]
    assert bins.loc[bins.phase_bin == 2, "count"].iloc[0] == 2
    assert bins.loc[bins.phase_bin == 2, "median_flux"].iloc[0] == -2
    data.loc[0, "prepared_flux"] = np.nan
    points, _ = fold_curve(data, 4)
    assert len(points) == 4
    with pytest.raises(ValueError):
        fold_curve(data, 0)
