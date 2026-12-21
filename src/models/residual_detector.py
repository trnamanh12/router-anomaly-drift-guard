"""Zero-label residual-based anomaly detectors powered by LightGBM and XGBoost.

Formulation:
- Train one regressor per target metric on NORMAL-ONLY telemetry (0 fault labels).
- Predict expected value y_hat_i(t) from concurrent other metrics + causal lags/time.
- Compute hourly standardized prediction residuals:
      z_i(t) = |y_i(t) - y_hat_i(t)| / sigma_val_i(hour)
- Aggregate across metrics (max or L2 norm) and calibrate threshold at the
  99.5th percentile of clean validation data (Days 21-25) to control false-alarm rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import DEFAULT_SEED, TARGET_METRICS
from src.models.features import apply_maintenance_prefilter, regressor_feature_columns

BackendType = Literal["lightgbm", "xgboost"]
AggType = Literal["max", "l2"]


@dataclass
class DetectionResult:
    """Structured prediction output for evaluation, drift tracking, and SHAP explainability."""

    scores: np.ndarray
    alerts: np.ndarray
    threshold: float
    predictions: pd.DataFrame
    signed_residuals: pd.DataFrame
    z_scores: pd.DataFrame


def _create_regressor(backend: BackendType, seed: int) -> Any:
    """Instantiate a lightweight, deterministic tree regressor."""
    if backend == "lightgbm":
        return lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.06,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=20,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    if backend == "xgboost":
        return xgb.XGBRegressor(
            n_estimators=120,
            learning_rate=0.06,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
    raise ValueError(f"Unsupported backend: {backend!r}")


class ResidualAnomalyDetector:
    """Self-supervised multi-target residual detector (normal-only training)."""

    def __init__(
        self,
        backend: BackendType = "lightgbm",
        target_metrics: tuple[str, ...] = TARGET_METRICS,
        threshold_quantile: float = 0.995,
        aggregation: AggType = "max",
        seed: int = DEFAULT_SEED,
    ) -> None:
        if not (0.5 < threshold_quantile < 1.0):
            raise ValueError("threshold_quantile must lie strictly in (0.5, 1.0)")
        self.backend = backend
        self.target_metrics = target_metrics
        self.threshold_quantile = threshold_quantile
        self.aggregation = aggregation
        self.seed = seed

        self.models: dict[str, Any] = {}
        self.feature_map: dict[str, list[str]] = {}
        self.hourly_sigma: dict[str, pd.Series] = {}
        self.global_sigma: dict[str, float] = {}
        self.threshold: float = float("inf")
        self._fitted: bool = False

    def fit(
        self, train_features: pd.DataFrame, val_features: pd.DataFrame
    ) -> ResidualAnomalyDetector:
        """Fit normal-only regressors on train_features and calibrate thresholds on val_features."""
        train_clean = train_features[~train_features["is_maintenance_window"].astype(bool)]
        val_clean = val_features[~val_features["is_maintenance_window"].astype(bool)]
        if train_clean.empty or val_clean.empty:
            raise ValueError("Non-maintenance train and validation frames must be non-empty")

        self.models.clear()
        self.feature_map.clear()
        for idx, metric in enumerate(self.target_metrics):
            feat_cols = regressor_feature_columns(metric)
            model = _create_regressor(self.backend, self.seed + idx)
            model.fit(train_clean[feat_cols], train_clean[metric])
            self.models[metric] = model
            self.feature_map[metric] = feat_cols

        self._fitted = True
        self.recalibrate_thresholds(val_clean)
        return self

    def _compute_raw_residuals(self, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute expected values and signed residuals (`actual - predicted`)."""
        if not self._fitted:
            raise RuntimeError("ResidualAnomalyDetector must be fitted before inference")

        preds = pd.DataFrame(index=features.index)
        signed = pd.DataFrame(index=features.index)
        for metric in self.target_metrics:
            feat_cols = self.feature_map[metric]
            yhat = self.models[metric].predict(features[feat_cols])
            preds[metric] = yhat
            signed[metric] = features[metric].to_numpy() - yhat
        return preds, signed

    def _aggregate_z(self, z_df: pd.DataFrame) -> np.ndarray:
        """Aggregate standardized per-metric residual z-scores into a scalar score."""
        values = z_df.to_numpy(dtype=float)
        if self.aggregation == "max":
            return np.max(values, axis=1)
        if self.aggregation == "l2":
            return np.linalg.norm(values, axis=1)
        raise ValueError(f"Unsupported aggregation: {self.aggregation!r}")

    def recalibrate_thresholds(self, val_features: pd.DataFrame) -> float:
        """Recompute hourly residual scales and dynamic 99.5th-percentile threshold."""
        if not self._fitted:
            raise RuntimeError("ResidualAnomalyDetector must be fitted before calibration")

        val_clean = val_features[~val_features["is_maintenance_window"].astype(bool)]
        if val_clean.empty:
            raise ValueError("Validation frame has no non-maintenance rows")

        _, signed = self._compute_raw_residuals(val_clean)
        hours = val_clean["hour_of_day"]

        self.hourly_sigma.clear()
        self.global_sigma.clear()
        z_val = pd.DataFrame(index=val_clean.index)
        for metric in self.target_metrics:
            abs_res = signed[metric].abs()
            g_sigma = max(float(abs_res.std(ddof=1)), float(abs_res.mean()), 1e-3)
            # Small safety floor (25% of global sigma) prevents division spikes on quiet hours.
            floor = max(0.25 * g_sigma, 1e-3)
            by_hour = abs_res.groupby(hours).std(ddof=1).fillna(g_sigma).clip(lower=floor)
            self.global_sigma[metric] = g_sigma
            self.hourly_sigma[metric] = by_hour
            denom = hours.map(by_hour).fillna(g_sigma).to_numpy(dtype=float)
            z_val[metric] = abs_res.to_numpy(dtype=float) / denom

        scores = self._aggregate_z(z_val)
        self.threshold = float(np.quantile(scores, self.threshold_quantile))
        return self.threshold

    def predict(self, features: pd.DataFrame) -> DetectionResult:
        """Score telemetry rows and emit maintenance-suppressed binary alerts."""
        preds, signed = self._compute_raw_residuals(features)
        hours = features["hour_of_day"]

        z_df = pd.DataFrame(index=features.index)
        for metric in self.target_metrics:
            g_sigma = self.global_sigma[metric]
            denom = hours.map(self.hourly_sigma[metric]).fillna(g_sigma).to_numpy(dtype=float)
            z_df[metric] = np.abs(signed[metric].to_numpy(dtype=float)) / denom

        scores = self._aggregate_z(z_df)
        raw_alerts = (scores > self.threshold).astype(int)
        alerts = apply_maintenance_prefilter(
            raw_alerts, features["is_maintenance_window"].to_numpy()
        )
        return DetectionResult(
            scores=scores,
            alerts=alerts,
            threshold=self.threshold,
            predictions=preds,
            signed_residuals=signed,
            z_scores=z_df,
        )
