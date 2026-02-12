"""Tests for PyTorch Dataset classes."""

import numpy as np
import pytest
import torch

from src.data.dataset import NILMDataset


class TestNILMDataset:
    def test_length(self):
        X = np.random.randn(100, 599).astype(np.float32)
        y = np.random.randn(100).astype(np.float32)
        ds = NILMDataset(X, y)
        assert len(ds) == 100

    def test_shapes(self):
        X = np.random.randn(50, 599).astype(np.float32)
        y = np.random.randn(50).astype(np.float32)
        ds = NILMDataset(X, y)
        x_item, y_item = ds[0]
        assert x_item.shape == (1, 599)  # (C, W)
        assert y_item.shape == (1,)

    def test_dtype(self):
        X = np.random.randn(10, 599).astype(np.float32)
        y = np.random.randn(10).astype(np.float32)
        ds = NILMDataset(X, y)
        x_item, y_item = ds[0]
        assert x_item.dtype == torch.float32
        assert y_item.dtype == torch.float32

    def test_values_preserved(self):
        X = np.ones((5, 599), dtype=np.float32) * 42.0
        y = np.ones(5, dtype=np.float32) * 7.0
        ds = NILMDataset(X, y)
        x_item, y_item = ds[0]
        assert x_item[0, 0].item() == pytest.approx(42.0)
        assert y_item[0].item() == pytest.approx(7.0)

    def test_different_batch_sizes(self):
        """Dataset works with DataLoader for various batch sizes."""
        from torch.utils.data import DataLoader

        X = np.random.randn(100, 599).astype(np.float32)
        y = np.random.randn(100).astype(np.float32)
        ds = NILMDataset(X, y)

        for bs in [1, 16, 64, 100]:
            loader = DataLoader(ds, batch_size=bs, shuffle=False)
            batch_x, batch_y = next(iter(loader))
            assert batch_x.shape[0] == bs
            assert batch_x.shape[1] == 1
            assert batch_x.shape[2] == 599
