"""End-to-end inference pipeline for NILM Seq2Point model.

Loads a trained model, preprocesses raw aggregate data, runs prediction,
and denormalizes outputs back to Watts.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.data.preprocessing import (
    NormalizationParams,
    clean_data,
    create_sliding_windows,
    denormalize,
    find_continuous_segments,
    load_raw_data,
    normalize,
    temporal_train_val_test_split,
)
from src.models.nilm.seq2point import Seq2PointCNN

logger = logging.getLogger(__name__)


class NILMPredictor:
    """Runs inference for a single appliance using a trained Seq2Point model.

    Args:
        model: Trained Seq2PointCNN instance.
        norm_params: Normalization parameters used during training.
        appliance: Target appliance name.
        window_size: Sliding window size (must match training).
        device: Inference device ("cpu" or "cuda").
    """

    def __init__(
        self,
        model: Seq2PointCNN,
        norm_params: NormalizationParams,
        appliance: str,
        window_size: int = 599,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.norm_params = norm_params
        self.appliance = appliance
        self.window_size = window_size
        self.device = device

    @torch.no_grad()
    def predict_normalized(self, X: np.ndarray) -> np.ndarray:
        """Run model on pre-windowed, normalized input.

        Args:
            X: Input windows, shape (n_windows, window_size).

        Returns:
            Normalized predictions, shape (n_windows,).
        """
        tensor = torch.from_numpy(X).float().unsqueeze(1).to(self.device)
        preds = self.model(tensor).cpu().numpy().squeeze(-1)
        return preds

    def predict_watts(self, X: np.ndarray) -> np.ndarray:
        """Run model and denormalize output back to Watts.

        Args:
            X: Input windows (normalized aggregate), shape (n_windows, window_size).

        Returns:
            Predictions in Watts, shape (n_windows,).
        """
        preds_norm = self.predict_normalized(X)
        preds_watts = denormalize(preds_norm, self.appliance, self.norm_params)
        return np.clip(preds_watts, 0, None)


def prepare_appliance_data(
    csv_path: str,
    appliance: str,
    window_size: int = 599,
    norm_method: str = "zscore",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    max_gap_seconds: float = 120,
) -> Dict:
    """Full preprocessing pipeline returning everything needed for training + evaluation.

    Args:
        csv_path: Path to the raw CSV file.
        appliance: Target appliance name.
        window_size: Sliding window size.
        norm_method: Normalization method ("zscore" or "minmax").
        train_ratio: Training set fraction.
        val_ratio: Validation set fraction.
        max_gap_seconds: Max gap before splitting segments.

    Returns:
        Dictionary with keys:
            - train, val, test: Tuple[np.ndarray, np.ndarray] (X, y)
            - norm_params: NormalizationParams
            - df_raw: Original raw DataFrame
            - df_clean: Cleaned DataFrame
            - segments: List of continuous segments
            - test_timestamps: DatetimeIndex for the test portion
    """
    df = load_raw_data(csv_path)
    df_raw = df.copy()
    df = clean_data(df)

    segments = find_continuous_segments(df, max_gap_seconds=max_gap_seconds)

    norm_cols = ["aggregate", appliance]
    df_norm, norm_params = normalize(df, columns=norm_cols, method=norm_method)

    all_X, all_y, all_ts = [], [], []
    half = window_size // 2

    for seg in segments:
        seg_norm = df_norm.loc[seg.index]
        agg = seg_norm["aggregate"].values
        tgt = seg_norm[appliance].values
        X_seg, y_seg = create_sliding_windows(agg, tgt, window_size=window_size)
        if len(X_seg) > 0:
            all_X.append(X_seg)
            all_y.append(y_seg)
            # Timestamps corresponding to each midpoint
            ts = seg.index[half : half + len(X_seg)]
            all_ts.append(ts)

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    timestamps = all_ts[0].append(all_ts[1:]) if len(all_ts) > 1 else all_ts[0]

    train, val, test = temporal_train_val_test_split(X, y, train_ratio, val_ratio)

    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    test_timestamps = timestamps[val_end:]

    # Also get raw (un-normalized) test ground truth in Watts
    y_test_watts = denormalize(test[1], appliance, norm_params)

    return {
        "train": train,
        "val": val,
        "test": test,
        "norm_params": norm_params,
        "df_raw": df_raw,
        "df_clean": df,
        "segments": segments,
        "test_timestamps": test_timestamps,
        "y_test_watts": y_test_watts,
    }


def build_and_train_quick(
    data: Dict,
    window_size: int = 599,
    conv_filters: list = None,
    conv_kernel_sizes: list = None,
    dense_units: list = None,
    dropout: float = 0.2,
    lr: float = 0.001,
    epochs: int = 50,
    batch_size: int = 128,
    device: str = "cpu",
) -> Tuple[Seq2PointCNN, "TrainHistory"]:
    """Build and train a Seq2Point model — convenience function for notebooks.

    Args:
        data: Output of prepare_appliance_data().
        window_size: Must match the data's window size.
        conv_filters: Conv1D filter counts.
        conv_kernel_sizes: Conv1D kernel sizes.
        dense_units: Dense layer sizes.
        dropout: Dropout rate.
        lr: Learning rate.
        epochs: Max training epochs.
        batch_size: Training batch size.
        device: "cpu" or "cuda".

    Returns:
        Tuple of (trained model, training history).
    """
    from src.data.dataloader import create_nilm_dataloaders
    from src.training.trainer import Trainer

    model = Seq2PointCNN(
        window_size=window_size,
        conv_filters=conv_filters,
        conv_kernel_sizes=conv_kernel_sizes,
        dense_units=dense_units,
        dropout=dropout,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    loaders = create_nilm_dataloaders(
        data["train"], data["val"], data["test"],
        batch_size=batch_size, num_workers=0,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.MSELoss(),
        device=device,
        scheduler=scheduler,
        early_stopping_patience=15,
    )
    history = trainer.fit(loaders["train"], loaders["val"], epochs=epochs)

    return model, history
