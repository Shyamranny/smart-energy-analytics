"""Visualization functions for NILM predictions and model evaluation.

All functions return matplotlib Figure objects so callers can show or save them.
"""

from typing import Dict, List, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.evaluation.metrics import f1_score_onoff, mae, nde, rmse, sae

# ---------------------------------------------------------------------------
# 1. Training curves
# ---------------------------------------------------------------------------


def plot_training_curves(
    train_loss: List[float],
    val_loss: List[float],
    learning_rates: Optional[List[float]] = None,
    title: str = "Training Curves",
) -> Figure:
    """Plot training/validation loss and optional LR schedule.

    Args:
        train_loss: Per-epoch training loss.
        val_loss: Per-epoch validation loss.
        learning_rates: Per-epoch learning rate (optional second axis).
        title: Figure title.

    Returns:
        Matplotlib Figure.
    """
    has_lr = learning_rates is not None and len(learning_rates) > 0
    fig, ax1 = plt.subplots(figsize=(10, 5))

    epochs = range(1, len(train_loss) + 1)
    ax1.plot(epochs, train_loss, label="Train Loss", linewidth=1.5)
    ax1.plot(epochs, val_loss, label="Val Loss", linewidth=1.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (MSE)")
    ax1.legend(loc="upper left")
    ax1.set_title(title)
    ax1.grid(True, alpha=0.3)

    if has_lr:
        ax2 = ax1.twinx()
        ax2.plot(epochs, learning_rates, color="gray", linestyle="--",
                 alpha=0.5, label="LR")
        ax2.set_ylabel("Learning Rate")
        ax2.legend(loc="upper right")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Predicted vs Actual — time-series overlay
# ---------------------------------------------------------------------------


def plot_prediction_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: Optional[pd.DatetimeIndex] = None,
    appliance: str = "Appliance",
    max_points: int = 2000,
) -> Figure:
    """Overlay predicted and actual power on a time axis.

    Args:
        y_true: Ground truth power in Watts.
        y_pred: Predicted power in Watts.
        timestamps: Optional datetime index for x-axis.
        appliance: Appliance name for labels.
        max_points: Subsample to this many points for readability.

    Returns:
        Matplotlib Figure.
    """
    step = max(1, len(y_true) // max_points)
    y_t = y_true[::step]
    y_p = y_pred[::step]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]})

    if timestamps is not None:
        ts = timestamps[::step]
        axes[0].plot(ts, y_t, label="Actual", linewidth=0.8, alpha=0.8)
        axes[0].plot(ts, y_p, label="Predicted", linewidth=0.8, alpha=0.8)
        axes[1].bar(ts, y_t - y_p, width=0.001, color="coral", alpha=0.6, label="Residual")
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    else:
        x = np.arange(len(y_t))
        axes[0].plot(x, y_t, label="Actual", linewidth=0.8, alpha=0.8)
        axes[0].plot(x, y_p, label="Predicted", linewidth=0.8, alpha=0.8)
        axes[1].bar(x, y_t - y_p, color="coral", alpha=0.6, label="Residual")

    axes[0].set_ylabel("Power (W)")
    axes[0].set_title(f"{appliance} — Predicted vs Actual")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("Error (W)")
    axes[1].set_xlabel("Time")
    axes[1].axhline(0, color="black", linewidth=0.5)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. ON/OFF state timeline
# ---------------------------------------------------------------------------


def plot_onoff_timeline(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
    timestamps: Optional[pd.DatetimeIndex] = None,
    appliance: str = "Appliance",
    max_points: int = 2000,
) -> Figure:
    """Show ON/OFF state comparison as coloured bars.

    Args:
        y_true: Ground truth power in Watts.
        y_pred: Predicted power in Watts.
        threshold: ON/OFF threshold in Watts.
        timestamps: Optional datetime index.
        appliance: Appliance name.
        max_points: Subsample limit.

    Returns:
        Matplotlib Figure.
    """
    step = max(1, len(y_true) // max_points)
    true_on = (y_true[::step] > threshold).astype(float)
    pred_on = (y_pred[::step] > threshold).astype(float)

    fig, axes = plt.subplots(3, 1, figsize=(14, 6), sharex=True)

    x = timestamps[::step] if timestamps is not None else np.arange(len(true_on))

    axes[0].fill_between(x, true_on, step="mid", alpha=0.7, color="#2ca02c", label="Actual ON")
    axes[0].set_ylabel("Actual")
    axes[0].set_ylim(-0.1, 1.3)
    axes[0].legend(loc="upper right")

    axes[1].fill_between(x, pred_on, step="mid", alpha=0.7, color="#1f77b4", label="Predicted ON")
    axes[1].set_ylabel("Predicted")
    axes[1].set_ylim(-0.1, 1.3)
    axes[1].legend(loc="upper right")

    # Agreement / disagreement
    agree = (true_on == pred_on).astype(float)
    axes[2].fill_between(x, agree, step="mid", alpha=0.5, color="#2ca02c", label="Agree")
    axes[2].fill_between(x, 1 - agree, step="mid", alpha=0.5, color="#d62728", label="Disagree")
    axes[2].set_ylabel("Match")
    axes[2].set_ylim(-0.1, 1.3)
    axes[2].legend(loc="upper right")

    if timestamps is not None:
        axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

    fig.suptitle(f"{appliance} — ON/OFF State (threshold={threshold}W)", fontsize=13)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Error distribution
# ---------------------------------------------------------------------------


def plot_error_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    appliance: str = "Appliance",
) -> Figure:
    """Histogram of prediction errors + summary statistics.

    Args:
        y_true: Ground truth in Watts.
        y_pred: Predicted in Watts.
        appliance: Appliance name.

    Returns:
        Matplotlib Figure.
    """
    errors = y_pred - y_true
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(errors, bins=80, edgecolor="black", alpha=0.7, density=True)
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[0].axvline(np.mean(errors), color="orange", linestyle="--",
                    label=f"Mean = {np.mean(errors):.1f}W")
    axes[0].set_xlabel("Prediction Error (W)")
    axes[0].set_ylabel("Density")
    axes[0].set_title(f"{appliance} — Error Distribution")
    axes[0].legend()

    # Scatter: actual vs predicted
    axes[1].scatter(y_true, y_pred, s=3, alpha=0.3)
    lims = [0, max(y_true.max(), y_pred.max()) * 1.05]
    axes[1].plot(lims, lims, "r--", linewidth=1, label="Perfect")
    axes[1].set_xlabel("Actual Power (W)")
    axes[1].set_ylabel("Predicted Power (W)")
    axes[1].set_title(f"{appliance} — Actual vs Predicted")
    axes[1].legend()
    axes[1].set_aspect("equal", adjustable="datalim")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Multi-appliance energy breakdown
# ---------------------------------------------------------------------------


def plot_energy_breakdown(
    predictions: Dict[str, np.ndarray],
    actuals: Dict[str, np.ndarray],
) -> Figure:
    """Side-by-side pie charts for predicted vs actual energy share.

    Args:
        predictions: {appliance_name: predicted_watts_array}.
        actuals: {appliance_name: actual_watts_array}.

    Returns:
        Matplotlib Figure.
    """
    appliances = list(actuals.keys())
    actual_totals = [np.sum(actuals[a]) for a in appliances]
    pred_totals = [np.sum(predictions[a]) for a in appliances]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].pie(actual_totals, labels=appliances, autopct="%1.1f%%", startangle=140)
    axes[0].set_title("Actual Energy Share")

    axes[1].pie(pred_totals, labels=appliances, autopct="%1.1f%%", startangle=140)
    axes[1].set_title("Predicted Energy Share")

    fig.suptitle("Energy Breakdown — Actual vs Predicted", fontsize=13, y=1.02)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Aggregate reconstruction
# ---------------------------------------------------------------------------


def plot_aggregate_reconstruction(
    true_aggregate: np.ndarray,
    pred_components: Dict[str, np.ndarray],
    timestamps: Optional[pd.DatetimeIndex] = None,
    max_points: int = 2000,
) -> Figure:
    """Compare true aggregate with sum-of-predicted-appliances.

    Args:
        true_aggregate: Ground truth aggregate Watts.
        pred_components: {appliance: predicted Watts array}.
        timestamps: Optional datetime index.
        max_points: Subsample limit.

    Returns:
        Matplotlib Figure.
    """
    pred_agg = np.sum(list(pred_components.values()), axis=0)

    step = max(1, len(true_aggregate) // max_points)
    true_sub = true_aggregate[::step]
    pred_sub = pred_agg[::step]

    fig, ax = plt.subplots(figsize=(14, 5))
    x = timestamps[::step] if timestamps is not None else np.arange(len(true_sub))

    ax.plot(x, true_sub, label="True Aggregate", linewidth=0.8, alpha=0.8, color="black")
    ax.plot(x, pred_sub, label="Reconstructed (sum of preds)", linewidth=0.8,
            alpha=0.8, color="#d62728", linestyle="--")

    # Stacked area for individual predictions
    bottom = np.zeros_like(pred_sub)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
    for i, (name, vals) in enumerate(pred_components.items()):
        v = vals[::step]
        ax.fill_between(x, bottom, bottom + v, alpha=0.3,
                        color=colors[i % len(colors)], label=name)
        bottom += v

    ax.set_ylabel("Power (W)")
    ax.set_xlabel("Time")
    ax.set_title("Aggregate Reconstruction — True vs Sum of Predicted Appliances")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    if timestamps is not None:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. Metrics summary table
# ---------------------------------------------------------------------------


def compute_metrics_table(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    thresholds: Dict[str, float],
) -> pd.DataFrame:
    """Compute all metrics for multiple appliances and return as a DataFrame.

    Args:
        results: {appliance: (y_true_watts, y_pred_watts)}.
        thresholds: {appliance: on/off threshold in Watts}.

    Returns:
        DataFrame with one row per appliance and metric columns.
    """
    rows = []
    for name, (y_true, y_pred) in results.items():
        thr = thresholds.get(name, 10)
        rows.append({
            "Appliance": name,
            "MAE (W)": round(mae(y_true, y_pred), 2),
            "RMSE (W)": round(rmse(y_true, y_pred), 2),
            "SAE": round(sae(y_true, y_pred), 4),
            "NDE": round(nde(y_true, y_pred), 4),
            "F1 (ON/OFF)": round(f1_score_onoff(y_true, y_pred, thr), 4),
            "ON% (True)": round((y_true > thr).mean() * 100, 1),
            "ON% (Pred)": round((y_pred > thr).mean() * 100, 1),
        })
    return pd.DataFrame(rows).set_index("Appliance")


def plot_metrics_bar(metrics_df: pd.DataFrame) -> Figure:
    """Bar chart of key metrics across appliances.

    Args:
        metrics_df: Output of compute_metrics_table().

    Returns:
        Matplotlib Figure.
    """
    plot_cols = ["MAE (W)", "RMSE (W)", "F1 (ON/OFF)"]
    available = [c for c in plot_cols if c in metrics_df.columns]

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for i, col in enumerate(available):
        metrics_df[col].plot(kind="bar", ax=axes[i], color=colors[:len(metrics_df)],
                             edgecolor="black", alpha=0.7)
        axes[i].set_title(col)
        axes[i].set_ylabel(col)
        axes[i].tick_params(axis="x", rotation=30)

    fig.suptitle("Model Performance — Per Appliance", fontsize=13, y=1.02)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 8. Cost estimation
# ---------------------------------------------------------------------------


def plot_cost_breakdown(
    actuals: Dict[str, np.ndarray],
    predictions: Dict[str, np.ndarray],
    sampling_interval_s: float = 18.0,
    cost_per_kwh: float = 0.15,
) -> Figure:
    """Estimated energy cost breakdown — actual vs predicted.

    Args:
        actuals: {appliance: actual watts array}.
        predictions: {appliance: predicted watts array}.
        sampling_interval_s: Seconds between samples.
        cost_per_kwh: Electricity price in $/kWh.

    Returns:
        Matplotlib Figure.
    """
    hours_per_sample = sampling_interval_s / 3600.0

    appliances = list(actuals.keys())
    actual_kwh = [np.sum(actuals[a]) * hours_per_sample / 1000.0 for a in appliances]
    pred_kwh = [np.sum(predictions[a]) * hours_per_sample / 1000.0 for a in appliances]
    actual_cost = [kwh * cost_per_kwh for kwh in actual_kwh]
    pred_cost = [kwh * cost_per_kwh for kwh in pred_kwh]

    x = np.arange(len(appliances))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(x - width / 2, actual_kwh, width, label="Actual", alpha=0.7, edgecolor="black")
    axes[0].bar(x + width / 2, pred_kwh, width, label="Predicted", alpha=0.7, edgecolor="black")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(appliances, rotation=30)
    axes[0].set_ylabel("Energy (kWh)")
    axes[0].set_title("Energy Consumption")
    axes[0].legend()

    axes[1].bar(x - width / 2, actual_cost, width, label="Actual", alpha=0.7,
                edgecolor="black", color="#2ca02c")
    axes[1].bar(x + width / 2, pred_cost, width, label="Predicted", alpha=0.7,
                edgecolor="black", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(appliances, rotation=30)
    axes[1].set_ylabel(f"Cost ($, at ${cost_per_kwh}/kWh)")
    axes[1].set_title("Estimated Cost")
    axes[1].legend()

    fig.suptitle("Energy & Cost Breakdown", fontsize=13, y=1.02)
    fig.tight_layout()
    return fig
