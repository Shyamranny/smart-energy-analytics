# Smart Energy Analytics Platform

A deep learning platform that disaggregates household electricity consumption from a single smart meter into per-appliance breakdowns using the **REDD** (Reference Energy Disaggregation Data Set).

The core model is a **Seq2Point CNN** for Non-Intrusive Load Monitoring (NILM) — it takes an aggregate power signal as input and predicts individual appliance power consumption without requiring separate sensors on each device.

## What This Project Does

```
Single Smart Meter Reading (aggregate watts)
        │
        ▼
┌─────────────────────────────┐
│  Seq2Point CNN (per device) │
└──────────┬──────────────────┘
           │
     ┌─────┼─────┬──────────┬──────────┐
     ▼     ▼     ▼          ▼          ▼
  Fridge  Micro  Light2   Light5    Light4
  14W MAE  0.5W  40W MAE  11W MAE   35W MAE
  F1=0.94        F1=0.90  F1=0.67   F1=0.67
```

From the disaggregated signals the platform derives:

- **ON/OFF state detection** per appliance
- **Energy share breakdown** (which appliance uses the most)
- **Cost estimation** (watts to dollars)
- **Aggregate reconstruction** (sum of predictions vs true meter)

## Dataset

**REDD House 3** from the [Kaggle subset](https://www.kaggle.com/datasets/pawelkauf/redd-part?select=house3_5devices_train.csv):

- 14,999 samples over ~5 days (2011-04-16 to 2011-04-21)
- 5 appliance channels: `refrigerator`, `microwave`, `lighting2`, `lighting5`, `lighting4`
- ~18-second sampling interval
- No aggregate column — synthesized by summing appliances

See `PROJECT_CONTEXT.md` for the full dataset specification.

## Folder Structure

```
smart-energy-analytics/
│
├── README.md                           ← This file
├── PROJECT_CONTEXT.md                  ← Full project specification & model details
├── requirements.txt                    ← Python dependencies
│
├── configs/
│   └── nilm_config.yaml               ← Hyperparameters, data paths, thresholds
│
├── data/
│   ├── raw/                            ← Original Kaggle CSVs (not committed)
│   │   ├── house3_5devices_train.csv   ← Main dataset (14,999 × 6)
│   │   └── dev1.csv … dev6.csv        ← Redundant per-device subsets
│   └── processed/                      ← EDA charts, checkpoints
│
├── notebooks/
│   ├── 01_eda.ipynb                    ← Exploratory Data Analysis
│   └── 02_nilm_experiments.ipynb       ← Full training + all 8 outcome charts
│
├── src/
│   ├── data/
│   │   ├── preprocessing.py            ← Load, clean, normalize, window, split
│   │   ├── dataset.py                  ← PyTorch NILMDataset class
│   │   └── dataloader.py              ← DataLoader factory
│   │
│   ├── models/nilm/
│   │   └── seq2point.py               ← Seq2Point CNN architecture
│   │
│   ├── training/
│   │   └── trainer.py                 ← Training loop, early stopping, checkpoints
│   │
│   ├── evaluation/
│   │   ├── metrics.py                 ← MAE, RMSE, SAE, NDE, F1
│   │   └── visualization.py           ← 8 chart types for client presentation
│   │
│   ├── inference/
│   │   └── predictor.py               ← End-to-end prediction pipeline
│   │
│   └── utils/
│       └── config.py                  ← YAML config loader
│
├── scripts/
│   └── train_nilm.py                  ← CLI training script
│
└── tests/
    ├── conftest.py                    ← Shared fixtures (synthetic data, batches)
    ├── test_data/
    │   ├── test_preprocessing.py      ← 16 tests: load, clean, normalize, window, split
    │   └── test_dataset.py            ← 5 tests: shapes, dtypes, batching
    ├── test_models/
    │   └── test_seq2point.py          ← 10 tests: forward, gradients, overfit, save/load
    ├── test_training/
    │   └── test_trainer.py            ← 6 tests: epoch, loss decrease, early stop, checkpoint
    └── test_evaluation/
        └── test_metrics.py            ← 12 tests: MAE, RMSE, SAE, NDE, F1 edge cases
```

## File Descriptions

### Source Code (`src/`)

| File | Description |
|------|-------------|
| `src/data/preprocessing.py` | Full data pipeline: CSV loading, cleaning (clip negatives, cap outliers), z-score/min-max normalization with invertible `denormalize()`, continuous segment detection across time gaps, Seq2Point sliding window creation, temporal train/val/test split |
| `src/data/dataset.py` | `NILMDataset` — PyTorch Dataset that wraps numpy windows into `(batch, 1, window_size)` input tensors and `(batch, 1)` target tensors |
| `src/data/dataloader.py` | Factory function `create_nilm_dataloaders()` that builds train/val/test DataLoaders with correct shuffle settings |
| `src/models/nilm/seq2point.py` | `Seq2PointCNN` — 5-layer 1D CNN with configurable filters, kernel sizes, dense layers, and dropout. Input: aggregate window, Output: single midpoint watt value |
| `src/training/trainer.py` | `Trainer` class with training loop, validation, `ReduceLROnPlateau` scheduler, early stopping, and model checkpointing |
| `src/evaluation/metrics.py` | Five metrics: `mae()`, `rmse()`, `sae()` (Signal Aggregate Error), `nde()` (Normalized Disaggregation Error), `f1_score_onoff()` |
| `src/evaluation/visualization.py` | Eight chart functions: training curves, predicted-vs-actual overlay, ON/OFF timeline, error distribution, energy breakdown pies, aggregate reconstruction, metrics bar chart, cost estimation |
| `src/inference/predictor.py` | `NILMPredictor` for running inference + denormalization; `prepare_appliance_data()` and `build_and_train_quick()` convenience functions |
| `src/utils/config.py` | `load_config()` — loads YAML files into Python dicts |

### Notebooks (`notebooks/`)

| Notebook | Description |
|----------|-------------|
| `01_eda.ipynb` | Exploratory Data Analysis: missing values, sampling intervals, distributions, correlations, time-series plots, ON/OFF state heatmaps, energy proportions |
| `02_nilm_experiments.ipynb` | Trains all 5 appliance models and generates 8 client-facing outcome charts (training curves, predictions, ON/OFF states, error analysis, metrics table, energy breakdown, aggregate reconstruction, cost estimation) |

### Configuration (`configs/`)

| File | Description |
|------|-------------|
| `nilm_config.yaml` | All hyperparameters: window size (599), conv architecture, learning rate (0.001), batch size (128), early stopping patience (15), train/val/test ratios (70/15/15), ON/OFF thresholds per appliance |

## Setup

### Prerequisites

- Python 3.9+
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Get the Data

Download the [REDD Kaggle subset](https://www.kaggle.com/datasets/pawelkauf/redd-part) and place the CSVs in `data/raw/`:

```
data/raw/house3_5devices_train.csv
data/raw/dev1.csv … dev6.csv
```

## How to Run

### Run the EDA Notebook

```bash
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb
```

Or open `notebooks/01_eda.ipynb` in VS Code / Jupyter and run all cells.

### Train a Single Appliance Model (CLI)

```bash
python scripts/train_nilm.py --config configs/nilm_config.yaml --appliance refrigerator
```

Available appliance names: `refrigerator`, `microwave`, `lighting2`, `lighting5`, `lighting4`.

The script will:
1. Load and preprocess `data/raw/house3_5devices_train.csv`
2. Create sliding windows and temporal train/val/test split
3. Train a Seq2Point CNN with early stopping
4. Save the best checkpoint to `data/processed/checkpoints/<appliance>/best_model.pt`
5. Print final test loss

### Train All Appliances + Generate All Charts

```bash
jupyter nbconvert --to notebook --execute notebooks/02_nilm_experiments.ipynb
```

Or open `notebooks/02_nilm_experiments.ipynb` and run all cells. This trains 5 models and produces all 8 outcome visualizations.

### Run Prediction Using a Trained Model

#### Option A: Train + Predict in One Script

```python
from src.inference.predictor import prepare_appliance_data, build_and_train_quick, NILMPredictor
from src.evaluation.metrics import mae, f1_score_onoff

# 1. Prepare data (loads CSV, cleans, normalizes, creates windows, splits)
data = prepare_appliance_data(
    "data/raw/house3_5devices_train.csv",
    appliance="refrigerator",
    window_size=99,
)

# 2. Train
model, history = build_and_train_quick(
    data,
    window_size=99,
    conv_filters=[16, 16, 32],
    conv_kernel_sizes=[5, 5, 3],
    dense_units=[128],
    epochs=40,
)

# 3. Predict on test set (output in Watts)
predictor = NILMPredictor(model, data["norm_params"], "refrigerator", window_size=99)
y_pred = predictor.predict_watts(data["test"][0])
y_true = data["y_test_watts"]

print(f"Predictions: {len(y_pred)} samples")
print(f"MAE: {mae(y_true, y_pred):.2f} W")
print(f"F1:  {f1_score_onoff(y_true, y_pred, threshold=50):.4f}")
```

#### Option B: Load a Saved Checkpoint

After training with the CLI script (`scripts/train_nilm.py`), a checkpoint is
saved to `data/processed/checkpoints/<appliance>/best_model.pt`. Load it like
this:

```python
import torch
from src.models.nilm.seq2point import Seq2PointCNN
from src.inference.predictor import prepare_appliance_data, NILMPredictor

# 1. Prepare data (needed for normalization params and test windows)
data = prepare_appliance_data(
    "data/raw/house3_5devices_train.csv",
    appliance="refrigerator",
    window_size=599,
)

# 2. Rebuild the same architecture and load weights
model = Seq2PointCNN(window_size=599)
checkpoint = torch.load(
    "data/processed/checkpoints/refrigerator/best_model.pt",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(checkpoint["model_state_dict"])
print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

# 3. Predict
predictor = NILMPredictor(model, data["norm_params"], "refrigerator", window_size=599)
y_pred = predictor.predict_watts(data["test"][0])  # Watts, clipped >= 0

print(f"Mean predicted power: {y_pred.mean():.1f} W")
print(f"Max predicted power:  {y_pred.max():.1f} W")
```

#### Option C: Predict on New / Unseen Data

If you have a new CSV with the same column format (`time`, plus appliance
columns), you can run the full pipeline on it:

```python
import numpy as np
from src.data.preprocessing import load_raw_data, clean_data, normalize, create_sliding_windows

# 1. Load and preprocess new data
df = load_raw_data("path/to/new_data.csv")
df = clean_data(df)

# 2. Normalize using the SAME params from training
df_norm, _ = normalize(df, ["aggregate", "refrigerator"], params=data["norm_params"])

# 3. Create sliding windows
X_new, _ = create_sliding_windows(
    df_norm["aggregate"].values,
    df_norm["refrigerator"].values,  # ignored if you only need predictions
    window_size=599,
)

# 4. Predict
y_pred = predictor.predict_watts(X_new)
print(f"Predicted {len(y_pred)} time points, range: {y_pred.min():.1f}–{y_pred.max():.1f} W")
```

#### Prediction Output

`predictor.predict_watts()` returns a numpy array of power values in **Watts**
(clipped to >= 0). Each value corresponds to the midpoint timestamp of its
input window. To derive ON/OFF states:

```python
threshold = 50  # Watts — see configs/nilm_config.yaml for per-appliance values
is_on = y_pred > threshold
print(f"Appliance ON for {is_on.mean() * 100:.1f}% of the time")
```

### Customize Hyperparameters

Edit `configs/nilm_config.yaml` to change:
- `model.window_size` — input window length (default: 599)
- `training.learning_rate` — Adam LR (default: 0.001)
- `training.epochs` — max epochs (default: 100)
- `training.early_stopping_patience` — early stop patience (default: 15)
- `evaluation.on_off_thresholds` — per-appliance ON/OFF watt thresholds

## Test Cases

### 58 Tests Across 4 Categories

**Data Pipeline (21 tests)** — `tests/test_data/`

| Test | What it verifies |
|------|-----------------|
| `TestLoadRawData::test_loads_valid_csv` | CSV loads with correct columns and datetime index |
| `TestLoadRawData::test_raises_on_missing_file` | FileNotFoundError on bad path |
| `TestLoadRawData::test_raises_on_missing_time_column` | ValueError when `time` column missing |
| `TestLoadRawData::test_aggregate_is_sum_of_appliances` | Synthetic aggregate = sum of all appliance columns |
| `TestCleanData::test_clips_negative_values` | Negative power values clipped to 0 |
| `TestCleanData::test_caps_outliers` | Values above percentile threshold are capped |
| `TestCleanData::test_preserves_shape` | Cleaning does not drop rows or columns |
| `TestNormalization::test_zscore_produces_zero_mean` | Z-score normalized data has ~0 mean |
| `TestNormalization::test_minmax_produces_01_range` | Min-max normalized data is in [0, 1] |
| `TestNormalization::test_denormalize_inverts_zscore` | Denormalize(normalize(x)) == x |
| `TestNormalization::test_denormalize_inverts_minmax` | Denormalize(normalize(x)) == x |
| `TestNormalization::test_apply_precomputed_params` | Pre-computed params reused on new data |
| `TestContinuousSegments::test_single_segment_when_no_gaps` | No split when data is continuous |
| `TestContinuousSegments::test_splits_on_large_gap` | Splits into 2 segments at a large gap |
| `TestContinuousSegments::test_empty_dataframe` | Handles empty input gracefully |
| `TestSlidingWindows::test_output_shapes` | X=(n, window_size), y=(n,) |
| `TestSlidingWindows::test_midpoint_target` | Target is the center value of the window |
| `TestSlidingWindows::test_too_short_signal` | Returns empty arrays when signal < window |
| `TestSlidingWindows::test_window_content` | Window contents match expected subsequences |
| `TestTemporalSplit::test_split_sizes` | 70/15/15 split produces correct counts |
| `TestTemporalSplit::test_no_temporal_leakage` | Train end < val start < test start |

**Dataset (5 tests)** — `tests/test_data/test_dataset.py`

| Test | What it verifies |
|------|-----------------|
| `test_length` | `len(dataset)` matches input array length |
| `test_shapes` | Items are `(1, 599)` input, `(1,)` target |
| `test_dtype` | All tensors are float32 |
| `test_values_preserved` | No data corruption during tensor conversion |
| `test_different_batch_sizes` | Works with batch sizes 1, 16, 64, 100 |

**Model (10 tests)** — `tests/test_models/test_seq2point.py`

| Test | What it verifies |
|------|-----------------|
| `test_default_instantiation` | Model builds with default config |
| `test_forward_output_shape` | Output is `(batch, 1)` |
| `test_forward_single_sample` | Works with batch_size=1 |
| `test_variable_batch_sizes` | Handles batch sizes 1, 4, 32, 128 |
| `test_custom_architecture` | Non-default filters/kernels/dense work |
| `test_gradient_flow` | Every parameter gets a non-zero gradient |
| `test_overfit_tiny_batch` | Loss decreases >50% on 8 samples in 200 steps |
| `test_save_load_produces_same_output` | Save + load = identical predictions |
| `test_mismatched_filter_kernel_raises` | ValueError if filter/kernel lists differ in length |
| `test_parameter_count_reasonable` | Param count is between 1M–100M |

**Training (6 tests)** — `tests/test_training/test_trainer.py`

| Test | What it verifies |
|------|-----------------|
| `test_one_epoch_completes` | Single epoch runs without error |
| `test_validation_completes` | Validation returns a positive loss |
| `test_loss_decreases` | Average of last 5 epochs < first 5 |
| `test_early_stopping` | Stops at patience+1 when LR=0 |
| `test_checkpoint_save_load` | Checkpoint file exists and loads correctly |
| `test_history_records_all_epochs` | History lists have correct length |

**Metrics (12 tests)** — `tests/test_evaluation/test_metrics.py`

| Test | What it verifies |
|------|-----------------|
| `TestMAE::test_identical_returns_zero` | MAE(x, x) == 0 |
| `TestMAE::test_known_value` | MAE([1,2,3], [2,3,4]) == 1.0 |
| `TestMAE::test_symmetric` | MAE(a, b) == MAE(b, a) |
| `TestRMSE::test_identical_returns_zero` | RMSE(x, x) == 0 |
| `TestRMSE::test_known_value` | Correct for known inputs |
| `TestRMSE::test_rmse_ge_mae` | RMSE >= MAE always |
| `TestSAE::test_identical_returns_zero` | SAE(x, x) == 0 |
| `TestSAE::test_known_value` | SAE = \|75-60\|/60 = 0.25 |
| `TestSAE::test_zero_true_returns_zero` | No division by zero |
| `TestNDE::test_identical_returns_zero` | NDE(x, x) == 0 |
| `TestNDE::test_zero_true_returns_zero` | No division by zero |
| `TestF1ScoreOnOff::test_known_f1` | tp=1, fp=1, fn=1 gives F1=0.5 |

## How to Verify

### Run All Tests

```bash
pytest tests/ -v
```

Expected output: **58 passed**.

### Run Tests with Coverage

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

### Run a Specific Test Category

```bash
# Data pipeline only
pytest tests/test_data/ -v

# Model only
pytest tests/test_models/ -v

# Training only
pytest tests/test_training/ -v

# Metrics only
pytest tests/test_evaluation/ -v
```

### Quick Smoke Test (train + predict in <30 seconds)

```bash
python -c "
from src.inference.predictor import prepare_appliance_data, build_and_train_quick, NILMPredictor

data = prepare_appliance_data('data/raw/house3_5devices_train.csv', 'refrigerator', window_size=99)
model, history = build_and_train_quick(data, window_size=99, conv_filters=[8,8], conv_kernel_sizes=[3,3], dense_units=[32], epochs=5)
predictor = NILMPredictor(model, data['norm_params'], 'refrigerator', window_size=99)
preds = predictor.predict_watts(data['test'][0])
print(f'Predicted {len(preds)} samples, mean={preds.mean():.1f}W, max={preds.max():.1f}W')
"
```

### Verify Notebook Outputs

```bash
# Re-execute and check for errors
jupyter nbconvert --to notebook --execute notebooks/02_nilm_experiments.ipynb --ExecutePreprocessor.timeout=600

# Check no cells errored
python -c "
import json
with open('notebooks/02_nilm_experiments.ipynb') as f:
    nb = json.load(f)
errors = [i for i,c in enumerate(nb['cells']) if any(o.get('output_type')=='error' for o in c.get('outputs',[]))]
print('PASS: No errors' if not errors else f'FAIL: Errors in cells {errors}')
"
```

## References

1. Zhang, C., et al. (2018). *Sequence-to-point learning with neural networks for NILM.* AAAI.
2. Kolter, J. Z., & Johnson, M. J. (2011). *REDD: A public data set for energy disaggregation research.* SIGKDD.
3. Kelly, J., & Knottenbelt, W. (2015). *Neural NILM: Deep neural networks applied to energy disaggregation.* BuildSys.
