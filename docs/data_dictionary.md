# Kepler light-curve dataset

## Source and provenance

- Dataset: [Exoplanet Hunting in Deep Space — Kepler Labelled Time Series Data](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data/data), published on Kaggle by keplersmachines.
- Downloaded: December 26, 2026, from the Kaggle dataset download endpoint.
- Local files: `data/raw/exoTrain.csv` and `data/raw/exoTest.csv`. These raw files are excluded from Git.
- The dataset is derived from Kepler observations. Consult the Kaggle page for the dataset's provenance and applicable usage terms.

## Schema and inspection

Each row represents a star's light curve. Both files contain 3,198 columns: `LABEL` (integer), followed by `FLUX.1` through `FLUX.3197` (floating-point measurements in observation order). Inspection with pandas found no missing or non-finite numeric values in either file.

| File | Rows | Label 1 | Label 2 |
| --- | ---: | ---: | ---: |
| `exoTrain.csv` | 5,087 | 5,050 | 37 |
| `exoTest.csv` | 570 | 565 | 5 |

The supplied labels use 1 for the negative class and 2 for the positive class. The positive class is rare, so class proportions and positive counts should accompany evaluation results.

## Analysis assumptions and limitations

- Flux columns are successive observations, ordered by the numeric suffix. Use observation index as the time axis until sampling cadence, timestamps, and gaps are independently verified.
- The values are treated as supplied flux measurements; their physical units and calibration are not established here. Do not describe them as lux or infer physical brightness units without evidence.
- Preserve the original training and test splits. Use the training data for development and keep the test data for final evaluation.
- A brightness dip or model prediction is a candidate signal, not confirmation of a planet. Stellar variability, eclipsing binaries, and instrumental effects can also produce dips.
- Preprocessing choices, including normalization, interpolation, detrending, and thresholds, must be documented and checked for their effect on transit-like signals. Do not assume division by median flux is suitable without inspecting its scale.
- Treat any estimated period as being in observation intervals unless a physical time scale is verified. The labels and dataset construction may limit how well results generalize to other observations.
