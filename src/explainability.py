"""Module 4: Residual decomposition, local SHAP explanations, and HITL feedback store.

Provides on-call engineers with per-alert root-cause attribution (actual vs.
expected from LightGBM/XGBoost + top SHAP drivers) and an idempotent SQLite
feedback store with a clear lifecycle gate for hybrid supervised promotion.
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import shap

from src.config import FEEDBACK_DB_PATH
from src.models.residual_detector import DetectionResult, ResidualAnomalyDetector

FeedbackVerdict = Literal["TRUE_FAULT", "NEW_NORMAL"]


@dataclass(frozen=True)
class ShapDriver:
    """Single feature contribution explaining the model's expected normal prediction."""

    feature: str
    feature_value: float
    shap_value: float


@dataclass(frozen=True)
class IncidentExplanation:
    """Actionable local explanation for one flagged router anomaly."""

    timestamp: str
    router_id: str
    top_metric: str
    actual_value: float
    expected_value: float
    residual: float
    z_score: float
    top_shap_drivers: tuple[ShapDriver, ...]
    summary: str


def explain_alert(
    detector: ResidualAnomalyDetector,
    features: pd.DataFrame,
    result: DetectionResult,
    row_idx: int,
    *,
    top_k: int = 3,
    explainer_cache: dict[str, Any] | None = None,
) -> IncidentExplanation:
    """Explain why row `row_idx` triggered an anomaly using residuals + local SHAP."""
    if row_idx < 0 or row_idx >= len(features):
        raise IndexError(f"row_idx {row_idx} out of bounds for {len(features)} rows")

    z_row = result.z_scores.iloc[row_idx]
    top_metric = str(z_row.idxmax())
    actual = float(features.iloc[row_idx][top_metric])
    expected = float(result.predictions.iloc[row_idx][top_metric])
    residual = float(result.signed_residuals.iloc[row_idx][top_metric])
    z_score = float(z_row[top_metric])
    ts = str(features.iloc[row_idx]["timestamp"])
    router_id = str(features.iloc[row_idx]["router_id"])

    feat_cols = detector.feature_map[top_metric]
    model = detector.models[top_metric]
    x_row = features.iloc[[row_idx]][feat_cols]

    cache = explainer_cache if explainer_cache is not None else {}
    if top_metric not in cache:
        cache[top_metric] = shap.TreeExplainer(model)
    explainer = cache[top_metric]

    shap_vals = np.asarray(explainer.shap_values(x_row)).reshape(-1)
    order = np.argsort(np.abs(shap_vals))[::-1][:top_k]
    drivers = tuple(
        ShapDriver(
            feature=feat_cols[i],
            feature_value=float(x_row.iloc[0, i]),
            shap_value=float(shap_vals[i]),
        )
        for i in order
    )

    driver_text = ", ".join(
        f"{d.feature}={d.feature_value:.2f} (SHAP {d.shap_value:+.2f})" for d in drivers
    )
    direction = "above" if residual > 0 else "below"
    summary = (
        f"[{router_id} @ {ts}] {top_metric} actual={actual:.2f} vs expected={expected:.2f} "
        f"({abs(residual):.2f} {direction} expected, z={z_score:.2f}). "
        f"Top drivers of expected baseline: {driver_text}."
    )
    return IncidentExplanation(
        timestamp=ts,
        router_id=router_id,
        top_metric=top_metric,
        actual_value=actual,
        expected_value=expected,
        residual=residual,
        z_score=z_score,
        top_shap_drivers=drivers,
        summary=summary,
    )


def _alert_id(router_id: str, timestamp: str, top_metric: str) -> str:
    """Deterministic idempotency key for an alert incident."""
    raw = f"{router_id}|{timestamp}|{top_metric}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


class FeedbackStore:
    """Lightweight SQLite store for human-in-the-loop alert verification."""

    def __init__(self, db_path: Path = FEEDBACK_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_feedback (
                    alert_id TEXT PRIMARY KEY,
                    router_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    top_metric TEXT NOT NULL,
                    actual_value REAL NOT NULL,
                    expected_value REAL NOT NULL,
                    z_score REAL NOT NULL,
                    verdict TEXT NOT NULL CHECK (verdict IN ('TRUE_FAULT', 'NEW_NORMAL')),
                    root_cause_tag TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record_feedback(
        self,
        explanation: IncidentExplanation,
        verdict: FeedbackVerdict,
        *,
        root_cause_tag: str = "unspecified",
        notes: str = "",
    ) -> str:
        """Persist engineer feedback idempotently (upsert on deterministic alert_id)."""
        if verdict not in ("TRUE_FAULT", "NEW_NORMAL"):
            raise ValueError(f"Invalid feedback verdict: {verdict!r}")

        aid = _alert_id(explanation.router_id, explanation.timestamp, explanation.top_metric)
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alert_feedback (
                    alert_id, router_id, timestamp, top_metric,
                    actual_value, expected_value, z_score,
                    verdict, root_cause_tag, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET
                    verdict = excluded.verdict,
                    root_cause_tag = excluded.root_cause_tag,
                    notes = excluded.notes,
                    created_at = excluded.created_at
                """,
                (
                    aid,
                    explanation.router_id,
                    explanation.timestamp,
                    explanation.top_metric,
                    explanation.actual_value,
                    explanation.expected_value,
                    explanation.z_score,
                    verdict,
                    root_cause_tag,
                    notes,
                    now,
                ),
            )
            conn.commit()
        return aid

    def summary_counts(self) -> dict[str, int]:
        """Return verified counts grouped by verdict."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT verdict, COUNT(*) FROM alert_feedback GROUP BY verdict"
            ).fetchall()
        counts = {"TRUE_FAULT": 0, "NEW_NORMAL": 0}
        for verdict, total in rows:
            counts[str(verdict)] = int(total)
        return counts

    def check_hybrid_promotion_ready(
        self,
        *,
        min_true_faults: int = 50,
        min_new_normal: int = 50,
    ) -> dict[str, Any]:
        """Evaluate lifecycle trigger to promote from zero-label to hybrid supervised model."""
        counts = self.summary_counts()
        ready = counts["TRUE_FAULT"] >= min_true_faults and counts["NEW_NORMAL"] >= min_new_normal
        return {
            "ready_for_hybrid_supervised": ready,
            "true_fault_count": counts["TRUE_FAULT"],
            "new_normal_count": counts["NEW_NORMAL"],
            "required_true_faults": min_true_faults,
            "required_new_normal": min_new_normal,
            "recommended_action": (
                "Train hybrid LightGBM/XGBoost classifier alongside residual detector."
                if ready
                else "Remain in zero-label residual mode and continue collecting verified labels."
            ),
        }
