"""Module 5b: Evaluation metrics, scenario breakdowns, and diagnostic plots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.models.residual_detector import DetectionResult


@dataclass(frozen=True)
class ModelMetrics:
    """Aggregate anomaly detection metrics including alert-fatigue rate."""

    model_name: str
    precision: float
    recall: float
    f1: float
    pr_auc: float
    false_alerts_per_router_day: float
    scenario_a_recall: float
    scenario_b_recall: float
    scenario_c_recall: float
    scenario_d_false_rate: float


def _router_days(df: pd.DataFrame) -> float:
    """Compute total router-days represented in a telemetry slice."""
    n_routers = max(1, int(df["router_id"].nunique()))
    span_days = max(
        (df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 86400.0,
        1.0 / 24.0,
    )
    return n_routers * span_days


def evaluate_model(
    model_name: str,
    df: pd.DataFrame,
    scores: np.ndarray,
    alerts: np.ndarray,
) -> ModelMetrics:
    """Compute classification metrics and scenario-specific recall/false-alarm rates."""
    y_true = df["ground_truth_label"].to_numpy(dtype=int)
    y_pred = np.asarray(alerts, dtype=int)
    y_score = np.asarray(scores, dtype=float)
    scenarios = df["scenario_type"].to_numpy()

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0

    false_positives = int(np.sum((y_true == 0) & (y_pred == 1)))
    fpd = false_positives / _router_days(df)

    def _slice_recall(tag: str) -> float:
        mask = scenarios == tag
        return float(np.mean(y_pred[mask] == 1)) if np.any(mask) else 0.0

    def _slice_fpr(tags: tuple[str, ...]) -> float:
        mask = np.isin(scenarios, tags)
        return float(np.mean(y_pred[mask] == 1)) if np.any(mask) else 0.0

    return ModelMetrics(
        model_name=model_name,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        pr_auc=round(pr_auc, 4),
        false_alerts_per_router_day=round(fpd, 2),
        scenario_a_recall=round(_slice_recall("scenario_a_known_fault"), 4),
        scenario_b_recall=round(_slice_recall("scenario_b_fan_failure"), 4),
        scenario_c_recall=round(_slice_recall("scenario_c_memory_leak"), 4),
        scenario_d_false_rate=round(
            _slice_fpr(("scenario_d_peak_load", "scenario_d_maintenance")), 4
        ),
    )


def metrics_to_frame(results: list[ModelMetrics]) -> pd.DataFrame:
    """Convert a list of ModelMetrics to a readable summary DataFrame."""
    return pd.DataFrame([r.__dict__ for r in results])


def save_fan_failure_plot(
    eval_df: pd.DataFrame,
    lgb_result: DetectionResult,
    output_path: Path,
    router_id: str = "rtr-edge-01",
) -> Path:
    """Plot Scenario B (Fan Failure): flat CPU vs 85°C temp vs LightGBM expectation."""
    sub_mask = (eval_df["router_id"] == router_id).to_numpy()
    sub = eval_df.loc[sub_mask].reset_index(drop=True)
    pred_temp = lgb_result.predictions.loc[sub_mask, "temp_c"].reset_index(drop=True)
    z_temp = lgb_result.z_scores.loc[sub_mask, "temp_c"].reset_index(drop=True)

    fan_indices = sub.index[sub["scenario_type"] == "scenario_b_fan_failure"]
    if len(fan_indices) == 0:
        return output_path
    start = max(0, int(fan_indices[0]) - 24)
    end = min(len(sub), int(fan_indices[0]) + 60)
    window = sub.iloc[start:end]

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    axes[0].plot(
        window["timestamp"], window["cpu_pct"], color="#1f77b4", label="CPU % (looks normal)"
    )
    axes[0].axhline(80, color="#d62728", linestyle="--", linewidth=1, label="Static rule (80%)")
    axes[0].set_ylabel("CPU (%)")
    axes[0].set_title(f"Scenario B: Fan Failure Caught by Residual Model ({router_id})")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(window["timestamp"], window["temp_c"], color="#d62728", label="Actual Temp (°C)")
    axes[1].plot(
        window["timestamp"],
        pred_temp.iloc[start:end],
        color="#2ca02c",
        linestyle="--",
        label="LightGBM Expected Temp (°C)",
    )
    axes[1].set_ylabel("Temp (°C)")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)

    axes[2].plot(
        window["timestamp"], z_temp.iloc[start:end], color="#9467bd", label="Temp Residual z-score"
    )
    axes[2].axhline(
        lgb_result.threshold,
        color="#111111",
        linestyle="--",
        label=f"Threshold ({lgb_result.threshold:.2f})",
    )
    axes[2].set_ylabel("z-score")
    axes[2].set_xlabel("Timestamp")
    axes[2].legend(loc="upper left")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def save_model_comparison_plot(summary_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot grouped bar chart comparing recall on Scenarios A/B/C and false-alarm rate on D."""
    cols = [
        ("scenario_a_recall", "A: Known Fault"),
        ("scenario_b_recall", "B: Fan Failure"),
        ("scenario_c_recall", "C: RAM Leak"),
        ("scenario_d_false_rate", "D: False Alarm Rate"),
    ]
    x = np.arange(len(summary_df))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, (col, label) in enumerate(cols):
        ax.bar(x + (i - 1.5) * width, summary_df[col], width=width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["model_name"], rotation=15, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Rate (0.0 - 1.0)")
    ax.set_title("Model Comparison: Fault Recall (A-C) vs False Alarm Trap (D)")
    ax.legend(ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def save_drift_timeline_plot(
    eval_df: pd.DataFrame,
    scores_before: np.ndarray,
    threshold_before: float,
    scores_after: np.ndarray,
    threshold_after: float,
    output_path: Path,
) -> Path:
    """Plot rolling daily anomaly scores across Pre-Drift, Data Drift (E), and Concept Drift (F)."""
    temp = pd.DataFrame(
        {
            "day": (eval_df["timestamp"] - eval_df["timestamp"].min()).dt.total_seconds() / 86400.0,
            "score_before": scores_before / max(threshold_before, 1e-6),
            "score_after": scores_after / max(threshold_after, 1e-6),
        }
    )
    temp["day_bin"] = temp["day"].astype(int)
    daily = temp.groupby("day_bin")[["score_before", "score_after"]].median().reset_index()

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.plot(
        daily["day_bin"] + 1,
        daily["score_before"],
        marker="o",
        label="Original Model (Score / Threshold)",
    )
    ax.plot(
        daily["day_bin"] + 1,
        daily["score_after"],
        marker="s",
        linestyle="--",
        label="Recalibrated Model (Score / Threshold)",
    )
    ax.axhline(1.0, color="#d62728", linestyle=":", linewidth=1.2, label="Alert Threshold (1.0x)")
    ax.axvspan(10, 19, color="#ffeb99", alpha=0.35, label="Scenario E: Data Drift")
    ax.axvspan(20, 30, color="#ffcccc", alpha=0.35, label="Scenario F: Concept Drift")

    ax.set_xlabel("Evaluation Day")
    ax.set_ylabel("Median Normalized Score (Score / Threshold)")
    ax.set_title("Model Drift & Post-Drift Recovery Across 30-Day Evaluation Stream")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
