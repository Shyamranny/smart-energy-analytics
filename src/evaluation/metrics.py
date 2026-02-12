"""Evaluation metrics for NILM and related models.

Metrics:
- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error
- SAE: Signal Aggregate Error
- NDE: Normalized Disaggregation Error
- F1 Score: For ON/OFF state classification
"""

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error.

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.

    Returns:
        MAE value.
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error.

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.

    Returns:
        RMSE value.
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def sae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Signal Aggregate Error.

    SAE = |sum(y_pred) - sum(y_true)| / sum(y_true)

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.

    Returns:
        SAE value. Returns 0.0 if y_true sums to 0.
    """
    total_true = np.sum(y_true)
    if total_true == 0:
        return 0.0
    return float(np.abs(np.sum(y_pred) - total_true) / total_true)


def nde(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized Disaggregation Error.

    NDE = sum((y_pred - y_true)^2) / sum(y_true^2)

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.

    Returns:
        NDE value. Returns 0.0 if y_true is all zeros.
    """
    denom = np.sum(y_true**2)
    if denom == 0:
        return 0.0
    return float(np.sum((y_pred - y_true) ** 2) / denom)


def f1_score_onoff(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> float:
    """F1 Score based on ON/OFF state derived from power threshold.

    Args:
        y_true: Ground truth power values.
        y_pred: Predicted power values.
        threshold: Power threshold (Watts) above which appliance is ON.

    Returns:
        F1 score (0 to 1).
    """
    true_on = y_true > threshold
    pred_on = y_pred > threshold

    tp = np.sum(true_on & pred_on)
    fp = np.sum(~true_on & pred_on)
    fn = np.sum(true_on & ~pred_on)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))
