"""Shared test fixtures for the smart-energy-analytics project."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.fixture
def sample_aggregate_signal():
    """Generate a synthetic aggregate power signal with known components."""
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
    """Generate a sample DataFrame mimicking REDD House 3 CSV structure."""
    n = 5000
    np.random.seed(42)
    # Create timestamps with ~18s interval (matching real data)
    start_time = 1302930703
    times = start_time + np.arange(n) * 18
    return pd.DataFrame(
        {
            "time": times,
            "lighting2": np.random.randint(0, 200, n),
            "lighting5": np.random.randint(0, 100, n),
            "lighting4": np.random.randint(0, 150, n),
            "refrigerator": np.where(
                np.random.random(n) > 0.3,
                np.random.randint(100, 200, n),
                np.random.randint(0, 5, n),
            ),
            "microwave": np.where(
                np.random.random(n) > 0.95, np.random.randint(1000, 1800, n), 0
            ),
        }
    )


@pytest.fixture
def sample_csv_path(sample_dataframe, tmp_path):
    """Write sample DataFrame to a temporary CSV and return its path."""
    path = tmp_path / "test_house.csv"
    sample_dataframe.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def nilm_window_batch():
    """Generate a batch of NILM sliding windows."""
    torch.manual_seed(42)
    batch_size = 16
    window_size = 599
    return torch.randn(batch_size, 1, window_size)


@pytest.fixture
def tiny_dataset():
    """Minimal dataset for overfitting tests."""
    torch.manual_seed(42)
    X = torch.randn(32, 1, 599)
    y = torch.randn(32, 1)
    return X, y
