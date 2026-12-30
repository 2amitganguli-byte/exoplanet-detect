import numpy as np
import pandas as pd
import pytest
from src.features import calculate_features
from src.prepare import prepare_curve


def make_curve(values):
    return prepare_curve(pd.Series({"star_id": "train_000001", **{f"FLUX.{i}": v for i, v in enumerate(values, 1)}}), "train")


def test_dip_statistics_and_runs():
    result = calculate_features(make_curve([0, 1, -1, 0, -10, -10, 1, 0, 1]), 2)
    assert result["median_flux"] == 0
    assert result["mad_flux"] == 1
    assert result["below_threshold_count"] == 2
    assert result["longest_below_threshold_run"] == 2
    assert result["dip_depth"] == 10


def test_constant_and_missing_curve():
    result = calculate_features(make_curve([7, 7, np.nan, 7]))
    assert result["valid_count"] == 3
    assert result["below_threshold_count"] is None
    assert result["lag1_autocorrelation"] is None
    assert result["dip_depth"] == 0


def test_missing_values_break_runs():
    result = calculate_features(make_curve([0, 1, -1, -10, np.nan, -10, 1, 0, 1]), 2)
    assert result["below_threshold_count"] == 2
    assert result["longest_below_threshold_run"] == 1
    with pytest.raises(ValueError):
        calculate_features(make_curve([1]), 0)
