"""Colocated tests for Module 4 (explainability/HITL) and Module 5 (drift/evaluation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.drift_monitor import compute_psi, detect_concept_drift, detect_data_drift
from src.explainability import FeedbackStore, IncidentExplanation


def test_psi_near_zero_for_same_distribution_and_high_for_shifted() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(50.0, 5.0, size=2000)
    same = rng.normal(50.0, 5.0, size=2000)
    shifted = rng.normal(75.0, 5.0, size=2000)

    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, shifted) > 0.50


def test_detect_data_drift_flags_shifted_metric() -> None:
    rng = np.random.default_rng(0)
    n = 500
    base = pd.DataFrame(
        {
            "cpu_pct": rng.normal(40, 5, n),
            "ram_pct": rng.normal(50, 2, n),
            "temp_c": rng.normal(45, 3, n),
            "traffic_mbps": rng.normal(300, 30, n),
            "packet_loss_pct": np.abs(rng.normal(0.05, 0.01, n)),
            "latency_ms": rng.normal(10, 1, n),
            "is_maintenance_window": False,
        }
    )
    shifted = base.copy()
    shifted["traffic_mbps"] = base["traffic_mbps"] * 1.9
    reports = {r.metric: r for r in detect_data_drift(base, shifted)}
    assert reports["traffic_mbps"].drifted
    assert reports["traffic_mbps"].severity == "severe"
    assert not reports["ram_pct"].drifted


def test_detect_concept_drift_flags_residual_shift_on_healthy_rows() -> None:
    rng = np.random.default_rng(1)
    n = 400
    base_res = pd.DataFrame({"temp_c": rng.normal(0.0, 1.0, n)})
    cur_res = pd.DataFrame({"temp_c": rng.normal(5.0, 1.1, n)})
    healthy = np.ones(n, dtype=bool)
    reports = detect_concept_drift(base_res, cur_res, healthy, metrics=("temp_c",))
    assert reports[0].drifted
    assert reports[0].mean_shift_z > 3.0


def test_feedback_store_idempotency_and_promotion_gate(tmp_path: Path) -> None:
    store = FeedbackStore(db_path=tmp_path / "feedback.sqlite")
    exp = IncidentExplanation(
        timestamp="2026-02-10 03:05:00",
        router_id="rtr-edge-01",
        top_metric="temp_c",
        actual_value=85.0,
        expected_value=40.0,
        residual=45.0,
        z_score=12.4,
        top_shap_drivers=(),
        summary="Fan failure test",
    )
    id1 = store.record_feedback(exp, "TRUE_FAULT", root_cause_tag="fan_failure")
    id2 = store.record_feedback(exp, "TRUE_FAULT", root_cause_tag="fan_failure_confirmed")
    assert id1 == id2
    counts = store.summary_counts()
    assert counts["TRUE_FAULT"] == 1
    assert counts["NEW_NORMAL"] == 0

    gate = store.check_hybrid_promotion_ready(min_true_faults=2, min_new_normal=1)
    assert not gate["ready_for_hybrid_supervised"]
