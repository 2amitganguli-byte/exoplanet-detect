"""Validate the original Kaggle CSV files before ingestion."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
EXPECTED_COLUMNS = ["LABEL", *(f"FLUX.{i}" for i in range(1, 3198))]


@pytest.fixture(scope="module", params=["exoTrain.csv", "exoTest.csv"])
def dataset(request):
    path = RAW_DIR / request.param
    if not path.is_file():
        pytest.skip(f"Download the Kaggle dataset to data/raw: {path.name} is missing")
    with path.open(newline="", encoding="utf-8-sig") as source:
        header = next(csv.reader(source))
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return path, header, frame


def test_columns_match_expected_order(dataset):
    _, header, _ = dataset
    assert header == EXPECTED_COLUMNS
    assert len(header) == len(set(header))


def test_labels_are_valid_and_present(dataset):
    _, _, frame = dataset
    assert not frame.empty
    labels = pd.to_numeric(frame["LABEL"], errors="coerce")
    assert labels.isin([1, 2]).all()


def test_flux_values_are_numeric_and_finite(dataset):
    _, _, frame = dataset
    flux = frame.drop(columns="LABEL").apply(pd.to_numeric, errors="coerce")
    assert np.isfinite(flux.to_numpy()).all(), "Flux contains missing, nonnumeric, or non-finite values"


def test_original_split_row_counts(dataset):
    path, _, frame = dataset
    expected = {"exoTrain.csv": 5087, "exoTest.csv": 570}
    assert len(frame) == expected[path.name]
