"""Tests for the training loop."""

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import NILMDataset
from src.models.nilm.seq2point import Seq2PointCNN
from src.training.trainer import Trainer


@pytest.fixture
def small_dataloaders():
    """Create tiny dataloaders for quick training tests."""
    np.random.seed(42)
    n_train, n_val = 64, 16
    window_size = 99  # small for speed

    X_train = np.random.randn(n_train, window_size).astype(np.float32)
    y_train = np.random.randn(n_train).astype(np.float32)
    X_val = np.random.randn(n_val, window_size).astype(np.float32)
    y_val = np.random.randn(n_val).astype(np.float32)

    train_loader = DataLoader(
        NILMDataset(X_train, y_train), batch_size=16, shuffle=True
    )
    val_loader = DataLoader(
        NILMDataset(X_val, y_val), batch_size=16, shuffle=False
    )
    return train_loader, val_loader, window_size


class TestTrainer:
    def test_one_epoch_completes(self, small_dataloaders):
        train_loader, val_loader, ws = small_dataloaders
        model = Seq2PointCNN(
            window_size=ws,
            conv_filters=[8, 8],
            conv_kernel_sizes=[3, 3],
            dense_units=[32],
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=nn.MSELoss(),
            device="cpu",
            early_stopping_patience=0,
        )
        loss = trainer.train_epoch(train_loader)
        assert isinstance(loss, float)
        assert loss > 0

    def test_validation_completes(self, small_dataloaders):
        train_loader, val_loader, ws = small_dataloaders
        model = Seq2PointCNN(
            window_size=ws,
            conv_filters=[8, 8],
            conv_kernel_sizes=[3, 3],
            dense_units=[32],
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=nn.MSELoss(),
            device="cpu",
        )
        val_loss = trainer.validate(val_loader)
        assert isinstance(val_loss, float)
        assert val_loss > 0

    def test_loss_decreases(self, small_dataloaders):
        """Training loss should decrease over several epochs."""
        train_loader, val_loader, ws = small_dataloaders
        model = Seq2PointCNN(
            window_size=ws,
            conv_filters=[8, 8],
            conv_kernel_sizes=[3, 3],
            dense_units=[32],
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=nn.MSELoss(),
            device="cpu",
            early_stopping_patience=0,
        )
        history = trainer.fit(train_loader, val_loader, epochs=20)
        # Loss should decrease: average of last 5 < average of first 5
        assert np.mean(history.train_loss[-5:]) < np.mean(history.train_loss[:5])

    def test_early_stopping(self, small_dataloaders):
        """Training should stop before max epochs when val loss plateaus."""
        train_loader, val_loader, ws = small_dataloaders
        model = Seq2PointCNN(
            window_size=ws,
            conv_filters=[8, 8],
            conv_kernel_sizes=[3, 3],
            dense_units=[32],
        )
        # Zero LR so val loss truly won't improve
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=nn.MSELoss(),
            device="cpu",
            early_stopping_patience=3,
        )
        history = trainer.fit(train_loader, val_loader, epochs=100)
        # Should stop at patience+1 epochs (1 initial best + 3 patience)
        assert len(history.train_loss) <= 5

    def test_checkpoint_save_load(self, small_dataloaders, tmp_path):
        train_loader, val_loader, ws = small_dataloaders
        model = Seq2PointCNN(
            window_size=ws,
            conv_filters=[8, 8],
            conv_kernel_sizes=[3, 3],
            dense_units=[32],
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=nn.MSELoss(),
            device="cpu",
            checkpoint_dir=str(tmp_path),
            early_stopping_patience=0,
        )
        trainer.fit(train_loader, val_loader, epochs=3)

        # Checkpoint should exist
        ckpt_path = tmp_path / "best_model.pt"
        assert ckpt_path.exists()

        # Load into new model
        model2 = Seq2PointCNN(
            window_size=ws,
            conv_filters=[8, 8],
            conv_kernel_sizes=[3, 3],
            dense_units=[32],
        )
        optimizer2 = torch.optim.Adam(model2.parameters())
        trainer2 = Trainer(
            model=model2,
            optimizer=optimizer2,
            criterion=nn.MSELoss(),
            device="cpu",
        )
        checkpoint = trainer2.load_checkpoint(str(ckpt_path))
        assert "epoch" in checkpoint
        assert "val_loss" in checkpoint

    def test_history_records_all_epochs(self, small_dataloaders):
        train_loader, val_loader, ws = small_dataloaders
        model = Seq2PointCNN(
            window_size=ws,
            conv_filters=[8, 8],
            conv_kernel_sizes=[3, 3],
            dense_units=[32],
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=nn.MSELoss(),
            device="cpu",
            early_stopping_patience=0,
        )
        n_epochs = 5
        history = trainer.fit(train_loader, val_loader, epochs=n_epochs)
        assert len(history.train_loss) == n_epochs
        assert len(history.val_loss) == n_epochs
        assert len(history.learning_rates) == n_epochs
