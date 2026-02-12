"""Generic training loop for PyTorch models with early stopping and checkpointing."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class TrainHistory:
    """Records training metrics over epochs."""

    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    learning_rates: list = field(default_factory=list)


class Trainer:
    """Training loop with early stopping, LR scheduling, and checkpointing.

    Args:
        model: PyTorch model to train.
        optimizer: Optimizer instance.
        criterion: Loss function.
        device: Device to train on ("cpu" or "cuda").
        scheduler: Optional LR scheduler.
        early_stopping_patience: Epochs to wait before early stopping.
            Set to 0 to disable.
        checkpoint_dir: Directory to save best model checkpoint.
            Set to None to disable checkpointing.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str = "cpu",
        scheduler: Optional[ReduceLROnPlateau] = None,
        early_stopping_patience: int = 15,
        checkpoint_dir: Optional[str] = None,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scheduler = scheduler
        self.early_stopping_patience = early_stopping_patience
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.history = TrainHistory()
        self.best_val_loss = float("inf")
        self.patience_counter = 0

    def train_epoch(self, dataloader: DataLoader) -> float:
        """Run one training epoch.

        Args:
            dataloader: Training DataLoader.

        Returns:
            Average training loss for the epoch.
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            y_pred = self.model(X_batch)
            loss = self.criterion(y_pred, y_batch)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> float:
        """Run validation.

        Args:
            dataloader: Validation DataLoader.

        Returns:
            Average validation loss.
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            y_pred = self.model(X_batch)
            loss = self.criterion(y_pred, y_batch)

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
    ) -> TrainHistory:
        """Full training loop with early stopping.

        Args:
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            epochs: Maximum number of epochs.

        Returns:
            TrainHistory with recorded metrics.
        """
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)

            current_lr = self.optimizer.param_groups[0]["lr"]
            self.history.train_loss.append(train_loss)
            self.history.val_loss.append(val_loss)
            self.history.learning_rates.append(current_lr)

            logger.info(
                "Epoch %d/%d — train_loss: %.6f, val_loss: %.6f, lr: %.2e",
                epoch,
                epochs,
                train_loss,
                val_loss,
                current_lr,
            )

            # LR scheduling
            if self.scheduler is not None:
                self.scheduler.step(val_loss)

            # Checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                if self.checkpoint_dir:
                    self._save_checkpoint(epoch, val_loss)
            else:
                self.patience_counter += 1

            # Early stopping
            if (
                self.early_stopping_patience > 0
                and self.patience_counter >= self.early_stopping_patience
            ):
                logger.info(
                    "Early stopping at epoch %d (patience=%d)",
                    epoch,
                    self.early_stopping_patience,
                )
                break

        return self.history

    def _save_checkpoint(self, epoch: int, val_loss: float) -> None:
        """Save model and optimizer state."""
        path = self.checkpoint_dir / "best_model.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_loss": val_loss,
            },
            path,
        )
        logger.info("Saved checkpoint at epoch %d (val_loss=%.6f)", epoch, val_loss)

    def load_checkpoint(self, path: str) -> Dict:
        """Load model and optimizer state from a checkpoint.

        Args:
            path: Path to the checkpoint file.

        Returns:
            Checkpoint dictionary with metadata.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info(
            "Loaded checkpoint from epoch %d (val_loss=%.6f)",
            checkpoint["epoch"],
            checkpoint["val_loss"],
        )
        return checkpoint
