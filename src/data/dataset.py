"""PyTorch Dataset classes for NILM Seq2Point model."""

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class NILMDataset(Dataset):
    """Dataset for Seq2Point NILM model.

    Each sample is a (window, target) pair where:
    - window: aggregate power signal of shape (1, window_size)
    - target: midpoint appliance power value of shape (1,)

    Args:
        X: Input windows, shape (n_samples, window_size).
        y: Target midpoint values, shape (n_samples,).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

        if self.X.ndim == 2:
            # Add channel dimension: (N, W) -> (N, 1, W)
            self.X = self.X.unsqueeze(1)
        if self.y.ndim == 1:
            # Add dimension: (N,) -> (N, 1)
            self.y = self.y.unsqueeze(1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]
