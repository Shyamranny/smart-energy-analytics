# Smart Energy Analytics Platform — Project Context

## Overview

This project builds a **Smart Energy Analytics Platform** using the REDD (Reference Energy Disaggregation Data Set) to develop four interconnected deep learning models for electricity usage analysis. The end goal is a **SaaS product** that can analyze household energy consumption from a single smart meter reading.

---

## Dataset: REDD (Reference Energy Disaggregation Data Set)

### Source

- **Kaggle**: <https://www.kaggle.com/datasets/pawelkauf/redd-part?select=house3_5devices_train.csv>
- **Original**: <http://redd.csail.mit.edu/>
- **Paper**: Kolter, J. Z., & Johnson, M. J. (2011). *REDD: A Public Data Set for Energy Disaggregation Research.* Workshop on Data Mining Applications in Sustainability (SIGKDD), San Diego, CA.

### Dataset Description

The REDD dataset contains real-world power consumption data from **6 houses** in the Boston area, collected over 4–6 weeks.

- **Low-frequency data (~1 Hz)**: Per-circuit real power measurements. Each house folder contains multiple channel files and a `label.dat` mapping channels to appliance names.
- **High-frequency data (~15 kHz)**: Current/voltage waveforms at the mains (not used in this project).
- **Kaggle subset**: Pre-processed CSVs with aggregate and per-appliance power, e.g., `house3_5devices_train.csv`.

### Known Appliances in REDD

| Appliance         | Typical Power (W) | Usage Pattern        |
|-------------------|--------------------|----------------------|
| Refrigerator      | 100–400            | Continuous, cyclic   |
| Microwave         | 1000–1800          | Short bursts         |
| Dishwasher        | 1200–2400          | Long cycles          |
| Washer/Dryer      | 500–5000           | Long cycles          |
| Kitchen Outlets   | Variable           | Intermittent         |
| Lighting          | 50–500             | Time-of-day patterns |
| Oven              | 2000–5000          | Occasional spikes    |
| Bathroom Outlet   | Variable           | Intermittent         |
| Electric Heater   | 1000–3000          | Seasonal             |
| Stove             | 1000–3000          | Meal-time patterns   |
| Disposal          | 500–1000           | Very short bursts    |
| Electronics       | 50–500             | Irregular            |
| Air Conditioner   | 1000–5000          | Seasonal, cyclic     |

### CSV Structure (Verified)

**Main file: `house3_5devices_train.csv`** — 14,999 rows × 6 columns:

```
time | lighting2 | lighting5 | lighting4 | refrigerator | microwave
```

- `time`: Unix epoch (int64), ~18-second median sampling interval
- `lighting2`: Lighting circuit 2 power (Watts, int, 0–362W)
- `lighting5`: Lighting circuit 5 power (Watts, int, 0–211W)
- `lighting4`: Lighting circuit 4 power (Watts, int, 0–203W)
- `refrigerator`: Refrigerator power (Watts, int, 0–916W)
- `microwave`: Microwave power (Watts, int, 0–1798W)

**No aggregate column** — synthetic aggregate must be computed by summing all appliance columns.

**No test split file** — temporal train/val/test split must be created from this single file.

**Device files: `dev1.csv`–`dev6.csv`** — Each has 2 columns (`time`, `dev`). These are **redundant subsets** of the main file:

| File | Appliance    | Rows  | Time Span |
|------|-------------|-------|-----------|
| dev1 | lighting2   | 3,842 | 1.6 days  |
| dev2 | lighting2   | 6,305 | 2.3 days  |
| dev3 | refrigerator| 8,051 | 3.1 days  |
| dev4 | microwave   | 8,983 | 3.6 days  |
| dev5 | lighting5   | 4,574 | 1.9 days  |
| dev6 | lighting4   | 4,003 | 1.7 days  |

> dev1 and dev2 are sequential time segments of lighting2. All dev files are exact subsets of the main file (verified by time-key join).

**Data timeframe**: 2011-04-16 to 2011-04-21 (~5 days), House 3, Boston area.

### Data Characteristics & Challenges

- **No aggregate column**: Must synthesize aggregate = sum of all 5 appliance columns. This means the aggregate is only a partial sum (House 3 has more circuits not captured here), so the NILM model will work with a "partial aggregate" scenario.
- **Imbalanced active/inactive windows**: Microwave (mean=6.7W, max=1798W) is OFF ~95% of the time; lighting circuits have long OFF periods too.
- **No missing values**: Kaggle version is pre-cleaned; no NaN/null values in any file.
- **Non-uniform sampling**: Median interval is ~18s but varies (max gap ~19 hours / 68,931s). Resampling or gap handling is required.
- **Small dataset**: Only ~15K samples over 5 days. Data augmentation or careful windowing strategy needed.
- **Noise**: Real-world measurements include sensor noise and overlapping appliance signatures.

---

## Project Architecture

### Model Pipeline

```
Aggregate Power Signal (single smart meter input)
        │
        ▼
┌──────────────────────────────────┐
│  MODEL 1: NILM Disaggregation   │  → Per-appliance power estimates
│  (Seq2Point CNN / UNet / WaveNet)│
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  MODEL 2: State Classification   │  → ON/OFF per appliance
│  (Binary CNN or LSTM)            │
└──────────────┬───────────────────┘
               │
        ┌──────┴──────┐
        ▼             ▼
┌───────────────┐ ┌──────────────────────┐
│  MODEL 3:     │ │  MODEL 4:            │
│  Anomaly      │ │  Usage Forecasting   │
│  Detection    │ │  (Transformer / LSTM)│
│  (LSTM        │ │                      │
│   AutoEncoder)│ │                      │
└───────────────┘ └──────────────────────┘
```

### Build Phases

| Phase | Model                    | Priority | Description                                                  |
|-------|--------------------------|----------|--------------------------------------------------------------|
| 1     | NILM Disaggregation      | HIGH     | Core model — predicts per-appliance power from aggregate     |
| 2     | Appliance State (ON/OFF) | MEDIUM   | Binary classification on disaggregated signals               |
| 3     | Usage Forecasting        | MEDIUM   | Time-series prediction of future consumption per appliance   |
| 4     | Anomaly Detection        | LOW      | Detect abnormal appliance behavior and energy waste          |

---

## Model Specifications

### Model 1: NILM Energy Disaggregation

**Goal**: Given aggregate household power signal → predict individual appliance power consumption.

**Architecture Options** (in order of recommendation):

1. **Seq2Point CNN** (Zhang et al., 2018)
   - Input: Window of aggregate power (e.g., 599 samples)
   - Output: Single midpoint value for target appliance
   - Architecture: 1D Conv layers → Dense layers → Single output
   - Train one model per appliance

2. **UNet / Seq2Seq**
   - Input: Sequence of aggregate power
   - Output: Sequence of appliance power (same length)
   - Better for continuous signal reconstruction

3. **WaveNet-style dilated convolutions**
   - Good for capturing long-range temporal dependencies

**Preprocessing**:
- Normalize: Per-appliance min-max or z-score normalization
- Sliding window: Window size 599 (Seq2Point) or variable
- Train/test split: By house (train on houses 2–6, test on house 1) OR temporal split within same house

**Loss Function**: MSE (Mean Squared Error) or MAE

**Evaluation Metrics**:
- MAE (Mean Absolute Error) per appliance
- SAE (Signal Aggregate Error) = |predicted_total - actual_total| / actual_total
- NDE (Normalized Disaggregation Error)
- F1 score on derived ON/OFF states

**Benchmark**: Random Forest achieves ~89%, Sparse Coding ~91% accuracy on REDD.

### Model 2: Appliance State Classification

**Goal**: Given disaggregated (or aggregate) signal → classify each appliance as ON or OFF.

**Architecture**:
- Lightweight 1D CNN or LSTM
- Binary cross-entropy loss
- Per-appliance threshold tuning

**Preprocessing**:
- Apply power threshold to define ground truth ON/OFF labels
  - E.g., Fridge ON if power > 50W, Microwave ON if power > 200W
- Handle class imbalance with oversampling or weighted loss

**Evaluation Metrics**:
- Accuracy, Precision, Recall, F1-score
- Confusion matrix per appliance

### Model 3: Usage Forecasting

**Goal**: Predict future power consumption per appliance (next hour, day, week).

**Architecture Options**:

1. **Temporal Fusion Transformer (TFT)**
   - Best for multi-horizon forecasting
   - Supports static (house type) + temporal (time features) + dynamic (weather) inputs

2. **LSTM / BiLSTM**
   - Simpler baseline for sequence-to-sequence forecasting

3. **N-BEATS or N-HiTS**
   - Pure time-series architectures, no external features needed

**Features to Engineer**:
- Hour of day, day of week, weekend flag, month
- Rolling statistics (mean, std over past N hours)
- Lag features (same hour yesterday, same day last week)
- Optional: Weather data (temperature, humidity) from Boston for REDD timeframe

**Loss Function**: MSE or Quantile Loss (for prediction intervals)

**Evaluation Metrics**:
- RMSE, MAE, MAPE per appliance
- Prediction interval coverage (if using quantile loss)

### Model 4: Anomaly Detection

**Goal**: Detect unusual appliance behavior patterns (e.g., fridge running nonstop, unusual overnight consumption).

**Architecture**:
- **LSTM Autoencoder**
  - Train on normal operating patterns
  - High reconstruction error → anomaly
- Alternative: **Variational Autoencoder (VAE)**

**Preprocessing**:
- Define "normal" windows per appliance (weekday vs weekend patterns)
- Feature engineering: cycle duration, power level, frequency of activations

**Threshold Strategy**:
- Reconstruction error > mean + 3*std → anomaly flag
- Or use learned threshold via validation set

**Evaluation Metrics**:
- Precision, Recall, F1 for anomaly detection
- False alarm rate
- Note: REDD has no labeled anomalies, so evaluation may require synthetic anomaly injection

---

## Tech Stack

### Core

| Component         | Technology                          |
|-------------------|-------------------------------------|
| Language          | Python 3.10+                        |
| Deep Learning     | PyTorch (preferred) or TensorFlow   |
| Data Processing   | Pandas, NumPy                       |
| Visualization     | Matplotlib, Seaborn, Plotly         |
| Experiment Track  | MLflow or Weights & Biases          |
| Testing           | pytest                              |

### Recommended Libraries

```
torch>=2.0
torchvision
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
plotly>=5.15
mlflow>=2.5        # experiment tracking
nilmtk             # optional: NILM-specific toolkit
pytest>=7.0
pytest-cov
```

### Optional (for production/SaaS)

```
fastapi             # API serving
uvicorn             # ASGI server
redis               # caching
celery              # async task queue
docker              # containerization
```

---

## Project Structure

```
smart-energy-analytics/
│
├── PROJECT_CONTEXT.md          ← This file
├── README.md
├── requirements.txt
├── setup.py
│
├── data/
│   ├── raw/                    ← Original Kaggle CSV files
│   │   ├── house3_5devices_train.csv
│   │   └── house3_5devices_test.csv   (if available)
│   ├── processed/              ← Cleaned, windowed, normalized data
│   └── external/               ← Weather data, metadata
│
├── notebooks/
│   ├── 01_eda.ipynb            ← Exploratory Data Analysis
│   ├── 02_nilm_experiments.ipynb
│   ├── 03_classification_experiments.ipynb
│   ├── 04_forecasting_experiments.ipynb
│   └── 05_anomaly_experiments.ipynb
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py          ← PyTorch Dataset classes
│   │   ├── preprocessing.py    ← Data cleaning, normalization
│   │   ├── feature_engineering.py
│   │   └── dataloader.py       ← DataLoader factory functions
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── nilm/
│   │   │   ├── __init__.py
│   │   │   ├── seq2point.py    ← Seq2Point CNN for disaggregation
│   │   │   ├── unet.py         ← UNet for seq2seq disaggregation
│   │   │   └── wavenet.py      ← WaveNet variant
│   │   │
│   │   ├── classifier/
│   │   │   ├── __init__.py
│   │   │   └── state_classifier.py  ← ON/OFF classification model
│   │   │
│   │   ├── forecaster/
│   │   │   ├── __init__.py
│   │   │   ├── lstm_forecaster.py
│   │   │   └── transformer_forecaster.py
│   │   │
│   │   └── anomaly/
│   │       ├── __init__.py
│   │       └── lstm_autoencoder.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py          ← Generic training loop
│   │   ├── callbacks.py        ← Early stopping, checkpointing
│   │   └── losses.py           ← Custom loss functions
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py          ← MAE, SAE, NDE, F1, etc.
│   │   └── visualization.py    ← Plot predictions vs actuals
│   │
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predictor.py        ← Production inference pipeline
│   │
│   └── utils/
│       ├── __init__.py
│       ├── config.py           ← Hyperparameter configs
│       ├── logger.py
│       └── helpers.py
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py             ← Shared fixtures
│   ├── test_data/
│   │   ├── test_preprocessing.py
│   │   ├── test_dataset.py
│   │   └── test_feature_engineering.py
│   ├── test_models/
│   │   ├── test_seq2point.py
│   │   ├── test_state_classifier.py
│   │   ├── test_lstm_forecaster.py
│   │   └── test_lstm_autoencoder.py
│   ├── test_training/
│   │   └── test_trainer.py
│   └── test_evaluation/
│       └── test_metrics.py
│
├── configs/
│   ├── nilm_config.yaml
│   ├── classifier_config.yaml
│   ├── forecaster_config.yaml
│   └── anomaly_config.yaml
│
├── scripts/
│   ├── train_nilm.py
│   ├── train_classifier.py
│   ├── train_forecaster.py
│   ├── train_anomaly.py
│   └── evaluate.py
│
└── api/                        ← Future SaaS API layer
    ├── main.py                 ← FastAPI app
    ├── routes/
    └── schemas/
```

---

## Implementation Guidelines

### Data Preprocessing Pipeline

```python
# Pseudocode for preprocessing steps

# 1. Load raw CSV
df = pd.read_csv("data/raw/house3_5devices_train.csv")

# 2. Inspect and rename columns
# IMPORTANT: Check actual column names first and adapt

# 3. Handle timestamps
# Convert to datetime, set as index, ensure uniform sampling

# 4. Handle missing values
# Forward fill for small gaps (<5 samples), drop larger gaps

# 5. Remove outliers
# Clip negative power values to 0
# Cap extreme values at 99.9th percentile per appliance

# 6. Normalize
# Per-appliance: (x - mean) / std  OR  (x - min) / (max - min)
# Store normalization params for inference

# 7. Create sliding windows
# NILM: input window = 599, output = midpoint
# Forecasting: input = past 24h, output = next 1h/24h

# 8. Train/val/test split
# Time-based split (no shuffling for time series!)
# 70% train / 15% validation / 15% test
```

### ON/OFF Threshold Definitions

```python
APPLIANCE_THRESHOLDS = {
    "refrigerator": 50,      # Watts
    "microwave": 200,
    "dishwasher": 10,
    "washer_dryer": 20,
    "kitchen_outlets": 10,
    "lighting": 10,
    "oven": 100,
    "air_conditioner": 100,
}
```

### Training Best Practices

1. **Use time-based splits** — never shuffle time-series data randomly.
2. **Train per-appliance models** for NILM and classification (not multi-output).
3. **Handle class imbalance**: Use weighted loss or oversampling for rare ON states.
4. **Early stopping**: Patience of 10–20 epochs on validation MAE.
5. **Learning rate scheduling**: ReduceLROnPlateau or cosine annealing.
6. **Gradient clipping**: Clip at 1.0 for LSTM-based models.
7. **Batch size**: 64–256 for CNN models, 32–128 for LSTM/Transformer.
8. **Reproducibility**: Set seeds for torch, numpy, random. Log all hyperparameters.

### Hyperparameter Defaults

```yaml
# NILM Seq2Point
nilm:
  window_size: 599
  learning_rate: 0.001
  batch_size: 128
  epochs: 100
  optimizer: adam
  conv_filters: [30, 30, 40, 50, 50]
  conv_kernel_sizes: [10, 8, 6, 5, 5]
  dense_units: [1024]
  dropout: 0.2

# State Classifier
classifier:
  window_size: 120
  learning_rate: 0.001
  batch_size: 64
  epochs: 50
  lstm_hidden: 128
  lstm_layers: 2

# Forecaster
forecaster:
  input_hours: 24
  forecast_horizon: 24
  learning_rate: 0.0001
  batch_size: 64
  epochs: 100
  d_model: 128
  n_heads: 4
  n_layers: 3

# Anomaly Detector
anomaly:
  window_size: 480
  learning_rate: 0.001
  batch_size: 64
  epochs: 80
  encoder_hidden: [128, 64, 32]
  decoder_hidden: [32, 64, 128]
  threshold_sigma: 3.0
```

---

## Test Case Guidelines

### What to Test

#### Data Tests (`tests/test_data/`)
- CSV loading handles missing/malformed files gracefully
- Preprocessing removes negative values, handles NaNs
- Normalization is invertible (denormalize → original values ± epsilon)
- Sliding window shapes are correct: `(batch, window_size)` for input, correct output shape
- Train/val/test splits have no temporal leakage
- ON/OFF labels match threshold logic exactly

#### Model Tests (`tests/test_models/`)
- Model instantiation with default config produces correct architecture
- Forward pass with dummy input returns expected output shape
- Model can overfit a tiny batch (memorization test — loss decreases to near 0)
- Gradient flow: all parameters receive non-zero gradients after backward pass
- Model handles variable batch sizes correctly
- Model save/load produces identical predictions

#### Training Tests (`tests/test_training/`)
- Training loop completes one epoch without errors
- Loss decreases after N training steps on a small dataset
- Early stopping triggers correctly when validation loss plateaus
- Checkpointing saves and restores model + optimizer state
- Learning rate scheduler updates LR as expected

#### Metrics Tests (`tests/test_evaluation/`)
- MAE, RMSE return 0 for identical prediction/target
- SAE computed correctly for known inputs
- F1 score handles edge cases (all zeros, all ones)
- Metrics handle denormalized values correctly

### Test Fixtures

```python
# conftest.py — shared fixtures

import pytest
import torch
import pandas as pd
import numpy as np

@pytest.fixture
def sample_aggregate_signal():
    """Generate a synthetic aggregate power signal."""
    np.random.seed(42)
    t = np.arange(0, 3600)  # 1 hour at 1Hz
    fridge = 150 + 50 * np.sin(2 * np.pi * t / 1800)  # cyclic
    microwave = np.zeros(3600)
    microwave[600:660] = 1200  # 1-min burst
    microwave[1800:1860] = 1500
    aggregate = fridge + microwave + np.random.normal(0, 10, 3600)
    return aggregate, fridge, microwave

@pytest.fixture
def sample_dataframe():
    """Generate a sample DataFrame mimicking REDD CSV structure."""
    n = 5000
    np.random.seed(42)
    return pd.DataFrame({
        "timestamp": pd.date_range("2011-04-18", periods=n, freq="1s"),
        "aggregate": np.random.uniform(200, 3000, n),
        "refrigerator": np.random.uniform(50, 400, n),
        "microwave": np.where(np.random.random(n) > 0.95, 1200, 0),
        "dishwasher": np.where(np.random.random(n) > 0.98, 1800, 0),
        "washer_dryer": np.where(np.random.random(n) > 0.97, 2500, 0),
        "lighting": np.random.uniform(0, 300, n),
    })

@pytest.fixture
def nilm_window_batch():
    """Generate a batch of NILM sliding windows."""
    batch_size = 16
    window_size = 599
    return torch.randn(batch_size, 1, window_size)

@pytest.fixture
def tiny_dataset():
    """Minimal dataset for overfitting tests."""
    X = torch.randn(32, 1, 599)
    y = torch.randn(32, 1)
    return X, y
```

---

## Key References

1. Kolter, J. Z., & Johnson, M. J. (2011). *REDD: A public data set for energy disaggregation research.* SIGKDD Workshop.
2. Zhang, C., et al. (2018). *Sequence-to-point learning with neural networks for non-intrusive load monitoring.* AAAI.
3. Shin, C., et al. (2019). *Subtask gated networks for non-intrusive load monitoring.* AAAI.
4. Kelly, J., & Knottenbelt, W. (2015). *Neural NILM: Deep neural networks applied to energy disaggregation.* BuildSys.
5. NILMTK: <https://github.com/nilmtk/nilmtk>

---

## SaaS Product Vision

### Target Markets

| Market              | Value Proposition                                              |
|---------------------|----------------------------------------------------------------|
| B2C Homeowners      | "Know what's eating your electricity" — app-based insights     |
| B2B Utilities       | Disaggregation-as-a-service for demand response programs       |
| B2B Property Mgmt   | Monitor appliance health across rental/commercial properties   |
| API-as-a-Service    | Let smart home platforms integrate the disaggregation engine   |

### API Endpoints (Future)

```
POST /api/v1/disaggregate       ← Upload aggregate signal → get per-appliance breakdown
POST /api/v1/classify           ← Get ON/OFF state for each appliance
POST /api/v1/forecast           ← Get next N hours predicted consumption
POST /api/v1/anomalies          ← Detect anomalies in recent data
GET  /api/v1/dashboard/{house}  ← Full analytics for a house
```

---

## Notes for Code Generation

- **Always inspect CSV columns first** before writing any processing code.
- **Use PyTorch** as the deep learning framework.
- **Type hints** on all function signatures.
- **Docstrings** (Google style) on all public classes and functions.
- **Config-driven**: All hyperparameters in YAML, never hardcoded.
- **Logging**: Use Python `logging` module, not print statements.
- **Device-agnostic**: All model code should handle CPU/GPU via `device` parameter.
- **Reproducibility**: Seed everything. Log all experiment configs.
- **No notebooks in production**: Notebooks for exploration only; all reusable code in `src/`.
