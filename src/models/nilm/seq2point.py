"""Seq2Point CNN model for NILM energy disaggregation.

Reference:
    Zhang, C., et al. (2018). Sequence-to-point learning with neural networks
    for non-intrusive load monitoring. AAAI.

Architecture:
    Input: (batch, 1, window_size) — 1D aggregate power signal
    → 5x [Conv1D → ReLU] blocks
    → Flatten → Dense → ReLU → Dropout → Dense → Output
    Output: (batch, 1) — single midpoint power value for target appliance
"""

from typing import List

import torch
import torch.nn as nn


class Seq2PointCNN(nn.Module):
    """Seq2Point CNN for Non-Intrusive Load Monitoring.

    Args:
        window_size: Length of the input aggregate power window.
        conv_filters: List of filter counts for each Conv1D layer.
        conv_kernel_sizes: List of kernel sizes for each Conv1D layer.
        dense_units: List of hidden units for dense layers after flattening.
        dropout: Dropout rate for dense layers.
    """

    def __init__(
        self,
        window_size: int = 599,
        conv_filters: List[int] = None,
        conv_kernel_sizes: List[int] = None,
        dense_units: List[int] = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        if conv_filters is None:
            conv_filters = [30, 30, 40, 50, 50]
        if conv_kernel_sizes is None:
            conv_kernel_sizes = [10, 8, 6, 5, 5]
        if dense_units is None:
            dense_units = [1024]

        if len(conv_filters) != len(conv_kernel_sizes):
            raise ValueError(
                "conv_filters and conv_kernel_sizes must have the same length"
            )

        # Build convolutional layers
        conv_layers = []
        in_channels = 1
        for filters, kernel_size in zip(conv_filters, conv_kernel_sizes):
            conv_layers.append(
                nn.Conv1d(
                    in_channels,
                    filters,
                    kernel_size=kernel_size,
                    padding="same",
                )
            )
            conv_layers.append(nn.ReLU())
            in_channels = filters

        self.conv = nn.Sequential(*conv_layers)

        # Compute flattened size after convolutions
        # With padding="same", output length equals input length
        flat_size = conv_filters[-1] * window_size

        # Build dense layers
        dense_layers = []
        in_features = flat_size
        for units in dense_units:
            dense_layers.append(nn.Linear(in_features, units))
            dense_layers.append(nn.ReLU())
            dense_layers.append(nn.Dropout(dropout))
            in_features = units

        # Output layer: single value
        dense_layers.append(nn.Linear(in_features, 1))

        self.dense = nn.Sequential(*dense_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, 1, window_size).

        Returns:
            Output tensor of shape (batch, 1).
        """
        # x: (B, 1, W)
        h = self.conv(x)  # (B, C_last, W)
        h = h.flatten(start_dim=1)  # (B, C_last * W)
        return self.dense(h)  # (B, 1)
