"""Data preprocessing pipeline for REDD NILM data.

Handles loading, cleaning, normalization, and sliding window creation
for the Seq2Point NILM model.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

APPLIANCES = ["refrigerator", "microwave", "lighting2", "lighting5", "lighting4"]


@dataclass
class NormalizationParams:
    """Stores per-column normalization parameters for invertible transforms."""

    method: str  # "zscore" or "minmax"
    params: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def add(self, column: str, **kwargs: float) -> None:
        """Add normalization params for a column."""
        self.params[column] = kwargs

    def get(self, column: str) -> Dict[str, float]:
        """Get normalization params for a column."""
        return self.params[column]


def load_raw_data(csv_path: str) -> pd.DataFrame:
    """Load raw REDD CSV and convert timestamps to datetime index.

    Args:
        csv_path: Path to the house3_5devices_train.csv file.

    Returns:
        DataFrame with datetime index and appliance + aggregate columns.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If expected columns are missing.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if "time" not in df.columns:
        raise ValueError("CSV must contain a 'time' column")

    # Identify appliance columns (everything except 'time')
    appliance_cols = [c for c in df.columns if c != "time"]
    if not appliance_cols:
        raise ValueError("CSV must contain at least one appliance column")

    df["datetime"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("datetime").sort_index()

    # Create synthetic aggregate
    df["aggregate"] = df[appliance_cols].sum(axis=1)

    logger.info(
        "Loaded %d rows, %d appliances, time range: %s to %s",
        len(df),
        len(appliance_cols),
        df.index.min(),
        df.index.max(),
    )
    return df


def clean_data(
    df: pd.DataFrame,
    clip_negative: bool = True,
    outlier_percentile: float = 99.9,
) -> pd.DataFrame:
    """Clean power consumption data.

    Args:
        df: Raw DataFrame with power columns.
        clip_negative: Whether to clip negative values to 0.
        outlier_percentile: Percentile at which to cap outlier values.

    Returns:
        Cleaned DataFrame.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    power_cols = [c for c in numeric_cols if c != "time"]

    df = df.copy()

    if clip_negative:
        for col in power_cols:
            neg_count = (df[col] < 0).sum()
            if neg_count > 0:
                logger.info("Clipping %d negative values in %s", neg_count, col)
                df[col] = df[col].clip(lower=0)

    if outlier_percentile < 100.0:
        for col in power_cols:
            cap = np.percentile(df[col].dropna(), outlier_percentile)
            clipped = (df[col] > cap).sum()
            if clipped > 0:
                logger.info(
                    "Capping %d values above %.1fW in %s", clipped, cap, col
                )
                df[col] = df[col].clip(upper=cap)

    # Recompute aggregate after cleaning if it exists
    appliance_cols = [c for c in power_cols if c != "aggregate"]
    if "aggregate" in df.columns and appliance_cols:
        df["aggregate"] = df[appliance_cols].sum(axis=1)

    return df


def normalize(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "zscore",
    params: Optional[NormalizationParams] = None,
) -> Tuple[pd.DataFrame, NormalizationParams]:
    """Normalize specified columns.

    Args:
        df: Input DataFrame.
        columns: Columns to normalize.
        method: "zscore" (zero mean, unit variance) or "minmax" (0-1 range).
        params: Pre-computed normalization params (for applying to test data).
            If None, params are computed from the data.

    Returns:
        Tuple of (normalized DataFrame, NormalizationParams).
    """
    df = df.copy()
    if params is None:
        params = NormalizationParams(method=method)
        for col in columns:
            if method == "zscore":
                mean = float(df[col].mean())
                std = float(df[col].std())
                if std == 0:
                    std = 1.0
                params.add(col, mean=mean, std=std)
            elif method == "minmax":
                min_val = float(df[col].min())
                max_val = float(df[col].max())
                if max_val == min_val:
                    max_val = min_val + 1.0
                params.add(col, min=min_val, max=max_val)
            else:
                raise ValueError(f"Unknown normalization method: {method}")

    for col in columns:
        p = params.get(col)
        if params.method == "zscore":
            df[col] = (df[col] - p["mean"]) / p["std"]
        elif params.method == "minmax":
            df[col] = (df[col] - p["min"]) / (p["max"] - p["min"])

    return df, params


def denormalize(
    values: np.ndarray,
    column: str,
    params: NormalizationParams,
) -> np.ndarray:
    """Reverse normalization for a single column.

    Args:
        values: Normalized values.
        column: Column name (to look up params).
        params: NormalizationParams used during normalization.

    Returns:
        Denormalized values.
    """
    p = params.get(column)
    if params.method == "zscore":
        return values * p["std"] + p["mean"]
    elif params.method == "minmax":
        return values * (p["max"] - p["min"]) + p["min"]
    else:
        raise ValueError(f"Unknown method: {params.method}")


def find_continuous_segments(
    df: pd.DataFrame,
    max_gap_seconds: float = 120,
) -> List[pd.DataFrame]:
    """Split DataFrame into continuous segments based on time gaps.

    Args:
        df: DataFrame with a datetime index (must be sorted).
        max_gap_seconds: Maximum allowed gap in seconds before splitting.

    Returns:
        List of continuous DataFrames.
    """
    if len(df) == 0:
        return []

    time_diffs = df["time"].diff()
    gap_mask = time_diffs > max_gap_seconds
    gap_indices = df.index[gap_mask]

    segments = []
    prev_idx = df.index[0]
    for gap_idx in gap_indices:
        segment = df.loc[prev_idx:gap_idx].iloc[:-1]
        if len(segment) > 0:
            segments.append(segment)
        prev_idx = gap_idx

    # Last segment
    last = df.loc[prev_idx:]
    if len(last) > 0:
        segments.append(last)

    logger.info(
        "Split %d rows into %d continuous segments (max_gap=%ds)",
        len(df),
        len(segments),
        max_gap_seconds,
    )
    return segments


def create_sliding_windows(
    aggregate: np.ndarray,
    target: np.ndarray,
    window_size: int = 599,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create Seq2Point sliding windows from aligned aggregate and target arrays.

    For each window of `window_size` aggregate samples, the target is the
    midpoint value of the target appliance signal.

    Args:
        aggregate: 1D array of aggregate power values.
        target: 1D array of target appliance power values (same length).
        window_size: Number of samples per input window (must be odd).

    Returns:
        Tuple of (X, y) where:
            X: shape (n_windows, window_size) — input windows
            y: shape (n_windows,) — midpoint target values
    """
    n = len(aggregate)
    if n < window_size:
        return np.array([]).reshape(0, window_size), np.array([])

    half = window_size // 2
    n_windows = n - window_size + 1

    X = np.zeros((n_windows, window_size), dtype=np.float32)
    y = np.zeros(n_windows, dtype=np.float32)

    for i in range(n_windows):
        X[i] = aggregate[i : i + window_size]
        y[i] = target[i + half]

    return X, y


def temporal_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]:
    """Split data temporally into train/val/test sets (no shuffling).

    Args:
        X: Input array of shape (n_samples, ...).
        y: Target array of shape (n_samples, ...).
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.

    Returns:
        Three tuples of (X_split, y_split) for train, val, test.
    """
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    logger.info(
        "Split: train=%d, val=%d, test=%d", len(X_train), len(X_val), len(X_test)
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
