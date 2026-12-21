"""Pre-filter quality gate and strictly point-in-time feature engineering.

Leakage Safeguards:
1. All rolling/lag features are computed per router sorted chronologically with
   `closed` backward windows and `.shift(1)` for lagged baselines — zero future data.
2. When predicting target metric `y_i(t)`, `regressor_feature_columns()` excludes
   `y_i(t)` AND every lag/rolling feature derived from `y_i`. Otherwise, during a
   sustained fault (e.g., 2-hour fan failure at 85°C or 12-hour RAM leak), the model
   would simply copy `y_i(t-1)` and silence the residual after one tick.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import NUMERIC_METRICS


def build_point_in_time_features(
    df: pd.DataFrame,
    freq_minutes: int = 5,
) -> pd.DataFrame:
    """Create cyclical time, router ID encoding, and causal rolling/lag features.

    Returns a new DataFrame aligned row-for-row with the input sorted by
    `(router_id, timestamp)`.
    """
    if df.empty:
        raise ValueError("Cannot build features from an empty DataFrame")

    ordered = df.sort_values(["router_id", "timestamp"]).reset_index(drop=True).copy()

    # Cyclical time encoding so 23:55 and 00:00 sit adjacent in feature space.
    hour_float = ordered["timestamp"].dt.hour + ordered["timestamp"].dt.minute / 60.0
    ordered["hour_of_day"] = ordered["timestamp"].dt.hour.astype(int)
    ordered["hour_sin"] = np.sin(2.0 * np.pi * hour_float / 24.0)
    ordered["hour_cos"] = np.cos(2.0 * np.pi * hour_float / 24.0)
    ordered["day_of_week"] = ordered["timestamp"].dt.day_of_week.astype(int)
    ordered["is_weekend"] = (ordered["day_of_week"] >= 5).astype(float)

    # Deterministic numeric router encoding so models can learn per-router hardware offsets.
    router_codes = {
        rid: float(idx) for idx, rid in enumerate(sorted(ordered["router_id"].unique()))
    }
    ordered["router_code"] = ordered["router_id"].map(router_codes).astype(float)

    steps_1h = max(2, int(round(60 / freq_minutes)))
    steps_24h = max(steps_1h * 2, int(round(24 * 60 / freq_minutes)))

    grouped = ordered.groupby("router_id", sort=False)
    for col in NUMERIC_METRICS:
        shifted = grouped[col].shift(1)
        ordered[f"{col}_lag1"] = shifted.bfill()
        ordered[f"{col}_delta1"] = (ordered[col] - ordered[f"{col}_lag1"]).fillna(0.0)
        ordered[f"{col}_roll1h_mean"] = (
            shifted.groupby(ordered["router_id"], sort=False)
            .rolling(window=steps_1h, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .bfill()
        )
        ordered[f"{col}_roll1h_std"] = (
            shifted.groupby(ordered["router_id"], sort=False)
            .rolling(window=steps_1h, min_periods=2)
            .std()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
        )
        ordered[f"{col}_roll24h_mean"] = (
            shifted.groupby(ordered["router_id"], sort=False)
            .rolling(window=steps_24h, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .bfill()
        )

    return ordered


def base_time_feature_columns() -> list[str]:
    """Return cyclical and router-context feature names."""
    return ["hour_sin", "hour_cos", "day_of_week", "is_weekend", "router_code"]


def regressor_feature_columns(target_metric: str) -> list[str]:
    """Return leak-free feature columns for predicting `target_metric`.

    Strictly excludes `target_metric` itself and all lag/delta/rolling columns
    derived from `target_metric` so cross-metric physics drive the expectation.
    """
    cols = base_time_feature_columns()
    for metric in NUMERIC_METRICS:
        if metric == target_metric:
            continue
        cols.extend(
            [
                metric,
                f"{metric}_lag1",
                f"{metric}_delta1",
                f"{metric}_roll1h_mean",
                f"{metric}_roll1h_std",
                f"{metric}_roll24h_mean",
            ]
        )
    return cols


def all_metric_feature_columns() -> list[str]:
    """Return all numeric metrics + cyclical context (used by unsupervised baselines)."""
    return [*NUMERIC_METRICS, *base_time_feature_columns()]


def apply_maintenance_prefilter(
    raw_alerts: np.ndarray,
    is_maintenance_window: np.ndarray,
) -> np.ndarray:
    """Suppress alerts during scheduled IT maintenance windows."""
    return np.where(
        np.asarray(is_maintenance_window, dtype=bool), 0, np.asarray(raw_alerts, dtype=int)
    )
