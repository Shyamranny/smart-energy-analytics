"""Tests for evaluation metrics."""

import numpy as np
import pytest

from src.evaluation.metrics import f1_score_onoff, mae, nde, rmse, sae


class TestMAE:
    def test_identical_returns_zero(self):
        y = np.array([1.0, 2.0, 3.0])
        assert mae(y, y) == pytest.approx(0.0)

    def test_known_value(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 3.0, 4.0])
        assert mae(y_true, y_pred) == pytest.approx(1.0)

    def test_symmetric(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([3.0, 4.0, 5.0])
        assert mae(y_true, y_pred) == mae(y_pred, y_true)


class TestRMSE:
    def test_identical_returns_zero(self):
        y = np.array([1.0, 2.0, 3.0])
        assert rmse(y, y) == pytest.approx(0.0)

    def test_known_value(self):
        y_true = np.array([0.0, 0.0])
        y_pred = np.array([3.0, 4.0])
        # sqrt((9+16)/2) = sqrt(12.5) ≈ 3.5355
        assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(12.5))

    def test_rmse_ge_mae(self):
        y_true = np.random.randn(100)
        y_pred = np.random.randn(100)
        assert rmse(y_true, y_pred) >= mae(y_true, y_pred)


class TestSAE:
    def test_identical_returns_zero(self):
        y = np.array([10.0, 20.0, 30.0])
        assert sae(y, y) == pytest.approx(0.0)

    def test_known_value(self):
        y_true = np.array([10.0, 20.0, 30.0])  # sum = 60
        y_pred = np.array([15.0, 25.0, 35.0])  # sum = 75
        assert sae(y_true, y_pred) == pytest.approx(15.0 / 60.0)

    def test_zero_true_returns_zero(self):
        y_true = np.array([0.0, 0.0, 0.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        assert sae(y_true, y_pred) == pytest.approx(0.0)


class TestNDE:
    def test_identical_returns_zero(self):
        y = np.array([1.0, 2.0, 3.0])
        assert nde(y, y) == pytest.approx(0.0)

    def test_zero_true_returns_zero(self):
        y_true = np.zeros(5)
        y_pred = np.ones(5)
        assert nde(y_true, y_pred) == pytest.approx(0.0)

    def test_known_value(self):
        y_true = np.array([1.0, 2.0])
        y_pred = np.array([2.0, 3.0])
        # sum((1)^2 + (1)^2) / sum(1 + 4) = 2/5 = 0.4
        assert nde(y_true, y_pred) == pytest.approx(0.4)


class TestF1ScoreOnOff:
    def test_perfect_prediction(self):
        y_true = np.array([0, 0, 100, 200, 0])
        y_pred = np.array([0, 0, 100, 200, 0])
        assert f1_score_onoff(y_true, y_pred, threshold=50) == pytest.approx(1.0)

    def test_all_zeros(self):
        y_true = np.zeros(10)
        y_pred = np.zeros(10)
        # No positive class: tp=0, fp=0, fn=0
        assert f1_score_onoff(y_true, y_pred, threshold=50) == pytest.approx(0.0)

    def test_all_ones(self):
        y_true = np.ones(10) * 200
        y_pred = np.ones(10) * 200
        assert f1_score_onoff(y_true, y_pred, threshold=50) == pytest.approx(1.0)

    def test_known_f1(self):
        y_true = np.array([0, 0, 100, 100, 0])
        y_pred = np.array([0, 100, 100, 0, 0])
        # true ON: idx 2,3. pred ON: idx 1,2
        # tp=1 (idx 2), fp=1 (idx 1), fn=1 (idx 3)
        # precision=1/2, recall=1/2, f1=0.5
        assert f1_score_onoff(y_true, y_pred, threshold=50) == pytest.approx(0.5)
