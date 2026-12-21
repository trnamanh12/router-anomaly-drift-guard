"""Comparison baselines: Static Threshold, Isolation Forest, and Supervised Ablation."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_SEED
from src.models.features import all_metric_feature_columns, apply_maintenance_prefilter


class StaticThresholdBaseline:
    """Traditional ISP rule baseline (CPU > 80% OR Traffic < 50 Mbps).

    Intentionally lacks maintenance suppression to illustrate alert fatigue
    from healthy evening peaks (20:00 streaming) and planned Sunday drops.
    """

    def __init__(self, cpu_high_pct: float = 80.0, traffic_low_mbps: float = 50.0) -> None:
        self.cpu_high_pct = cpu_high_pct
        self.traffic_low_mbps = traffic_low_mbps

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return `(scores, alerts)` for the static rule."""
        cpu_excess = np.maximum(0.0, df["cpu_pct"].to_numpy() - self.cpu_high_pct) / 20.0
        traffic_drop = np.maximum(0.0, self.traffic_low_mbps - df["traffic_mbps"].to_numpy()) / 50.0
        scores = np.maximum(cpu_excess, traffic_drop)
        alerts = (scores > 0.0).astype(int)
        return scores, alerts


class IsolationForestDetector:
    """Unsupervised multivariate baseline trained on normal-only feature vectors."""

    def __init__(
        self,
        threshold_quantile: float = 0.995,
        n_estimators: int = 200,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.threshold_quantile = threshold_quantile
        self.n_estimators = n_estimators
        self.seed = seed
        self.feature_cols = all_metric_feature_columns()
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination="auto",
            random_state=seed,
            n_jobs=-1,
        )
        self.threshold: float = float("inf")

    def fit(
        self, train_features: pd.DataFrame, val_features: pd.DataFrame
    ) -> IsolationForestDetector:
        """Fit scaler + Isolation Forest on non-maintenance normal rows and calibrate threshold."""
        train_clean = train_features[~train_features["is_maintenance_window"].astype(bool)]
        val_clean = val_features[~val_features["is_maintenance_window"].astype(bool)]

        x_train = self.scaler.fit_transform(train_clean[self.feature_cols])
        self.model.fit(x_train)

        x_val = self.scaler.transform(val_clean[self.feature_cols])
        # Negate decision_function so higher score means more anomalous.
        val_scores = -self.model.decision_function(x_val)
        self.threshold = float(np.quantile(val_scores, self.threshold_quantile))
        return self

    def predict(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Score telemetry and emit maintenance-suppressed binary alerts."""
        x = self.scaler.transform(features[self.feature_cols])
        scores = -self.model.decision_function(x)
        raw_alerts = (scores > self.threshold).astype(int)
        alerts = apply_maintenance_prefilter(
            raw_alerts, features["is_maintenance_window"].to_numpy()
        )
        return scores, alerts


class SupervisedAblationDetector:
    """Binary LightGBM trained ONLY on Scenario A known faults (ablation proof).

    Demonstrates why pure fault simulation excels on known signatures (Scenario A)
    but stays blind to unseen failure modes (Scenario B Fan Failure, Scenario C RAM Leak).
    """

    def __init__(self, threshold: float = 0.5, seed: int = DEFAULT_SEED) -> None:
        self.threshold = threshold
        self.feature_cols = all_metric_feature_columns()
        self.model = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.06,
            num_leaves=31,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(
        self, train_normal: pd.DataFrame, known_fault_rows: pd.DataFrame
    ) -> SupervisedAblationDetector:
        """Fit binary classifier on normal rows (0) + Scenario A synthetic faults (1)."""
        if known_fault_rows.empty:
            raise ValueError("known_fault_rows must be non-empty for supervised ablation")

        combined = pd.concat(
            [
                train_normal[self.feature_cols].assign(_y=0),
                known_fault_rows[self.feature_cols].assign(_y=1),
            ],
            ignore_index=True,
        )
        self.model.fit(combined[self.feature_cols], combined["_y"])
        return self

    def predict(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predict fault probability and maintenance-suppressed binary alerts."""
        probs = self.model.predict_proba(features[self.feature_cols])[:, 1]
        raw_alerts = (probs >= self.threshold).astype(int)
        alerts = apply_maintenance_prefilter(
            raw_alerts, features["is_maintenance_window"].to_numpy()
        )
        return probs, alerts
