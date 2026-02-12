"""DataLoader factory for NILM model training."""

from typing import Dict, Tuple

import numpy as np
from torch.utils.data import DataLoader

from src.data.dataset import NILMDataset


def create_nilm_dataloaders(
    train_data: Tuple[np.ndarray, np.ndarray],
    val_data: Tuple[np.ndarray, np.ndarray],
    test_data: Tuple[np.ndarray, np.ndarray],
    batch_size: int = 128,
    num_workers: int = 0,
) -> Dict[str, DataLoader]:
    """Create train/val/test DataLoaders for NILM.

    Args:
        train_data: Tuple of (X_train, y_train).
        val_data: Tuple of (X_val, y_val).
        test_data: Tuple of (X_test, y_test).
        batch_size: Batch size for all loaders.
        num_workers: Number of parallel data loading workers.

    Returns:
        Dictionary with keys "train", "val", "test" mapping to DataLoaders.
    """
    train_ds = NILMDataset(train_data[0], train_data[1])
    val_ds = NILMDataset(val_data[0], val_data[1])
    test_ds = NILMDataset(test_data[0], test_data[1])

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=False,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
    }
