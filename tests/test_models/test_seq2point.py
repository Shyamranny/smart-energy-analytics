"""Tests for the Seq2Point CNN model."""

import pytest
import torch
import torch.nn as nn

from src.models.nilm.seq2point import Seq2PointCNN


class TestSeq2PointCNN:
    def test_default_instantiation(self):
        model = Seq2PointCNN()
        assert isinstance(model, nn.Module)

    def test_forward_output_shape(self, nilm_window_batch):
        model = Seq2PointCNN(window_size=599)
        output = model(nilm_window_batch)
        assert output.shape == (16, 1)

    def test_forward_single_sample(self):
        model = Seq2PointCNN(window_size=599)
        x = torch.randn(1, 1, 599)
        output = model(x)
        assert output.shape == (1, 1)

    def test_variable_batch_sizes(self):
        model = Seq2PointCNN(window_size=599)
        for bs in [1, 4, 32, 128]:
            x = torch.randn(bs, 1, 599)
            output = model(x)
            assert output.shape == (bs, 1)

    def test_custom_architecture(self):
        model = Seq2PointCNN(
            window_size=99,
            conv_filters=[16, 32],
            conv_kernel_sizes=[5, 3],
            dense_units=[64, 32],
            dropout=0.1,
        )
        x = torch.randn(8, 1, 99)
        output = model(x)
        assert output.shape == (8, 1)

    def test_gradient_flow(self, nilm_window_batch):
        """All parameters receive gradients after backward pass."""
        model = Seq2PointCNN(window_size=599)
        output = model(nilm_window_batch)
        loss = output.sum()
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.all(
                param.grad == 0
            ), f"Zero gradient for {name}"

    def test_overfit_tiny_batch(self):
        """Model can memorize a tiny batch (loss decreases significantly)."""
        torch.manual_seed(42)
        # Use a small model for fast overfitting
        X = torch.randn(8, 1, 99)
        y = torch.randn(8, 1)
        model = Seq2PointCNN(
            window_size=99,
            conv_filters=[8, 8],
            conv_kernel_sizes=[3, 3],
            dense_units=[32],
            dropout=0.0,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
        criterion = nn.MSELoss()

        initial_loss = None
        for epoch in range(200):
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, y)
            if initial_loss is None:
                initial_loss = loss.item()
            loss.backward()
            optimizer.step()

        final_loss = loss.item()
        assert final_loss < initial_loss * 0.5, (
            f"Model did not overfit: initial={initial_loss:.4f}, final={final_loss:.4f}"
        )

    def test_save_load_produces_same_output(self, nilm_window_batch, tmp_path):
        """Saved and loaded model produces identical predictions."""
        model = Seq2PointCNN(window_size=599)
        model.eval()

        with torch.no_grad():
            output_before = model(nilm_window_batch).clone()

        path = tmp_path / "model.pt"
        torch.save(model.state_dict(), path)

        model2 = Seq2PointCNN(window_size=599)
        model2.load_state_dict(torch.load(path, weights_only=True))
        model2.eval()

        with torch.no_grad():
            output_after = model2(nilm_window_batch)

        torch.testing.assert_close(output_before, output_after)

    def test_mismatched_filter_kernel_raises(self):
        with pytest.raises(ValueError, match="same length"):
            Seq2PointCNN(
                conv_filters=[30, 30],
                conv_kernel_sizes=[10, 8, 6],
            )

    def test_parameter_count_reasonable(self):
        """Model should have a reasonable number of parameters."""
        model = Seq2PointCNN(window_size=599)
        n_params = sum(p.numel() for p in model.parameters())
        # Should be in the millions range for default config
        assert 1_000_000 < n_params < 100_000_000
