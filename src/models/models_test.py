"""Colocated tests for Module 3: features, residual detectors, and baselines."""

from __future__ import annotations

import numpy as np

from src.config import TimeSplitConfig
from src.generate_normal_data import generate_normal_telemetry, split_normal_telemetry
from src.models.baselines import IsolationForestDetector, StaticThresholdBaseline
from src.models.features import (
    apply_maintenance_prefilter,
    build_point_in_time_features,
    regressor_feature_columns,
)
from src.models.residual_detector import ResidualAnomalyDetector


def test_regressor_features_exclude_target_and_its_derived_columns() -> None:
    for target in ("temp_c", "cpu_pct", "ram_pct", "latency_ms", "packet_loss_pct"):
        cols = regressor_feature_columns(target)
        assert target not in cols
        assert all(not c.startswith(f"{target}_") for c in cols)


def test_maintenance_prefilter_suppresses_alerts() -> None:
    raw = np.array([1, 1, 0, 1])
    maint = np.array([True, False, True, False])
    filtered = apply_maintenance_prefilter(raw, maint)
    assert filtered.tolist() == [0, 1, 0, 1]


def test_lightgbm_residual_detector_catches_synthetic_fan_failure() -> None:
    cfg = TimeSplitConfig(total_days=10, train_end_day=6, val_end_day=8, freq_minutes=15)
    df = generate_normal_telemetry(split_config=cfg, seed=42)
    train_df, val_df, test_df = split_normal_telemetry(df, cfg)

    train_f = build_point_in_time_features(train_df, freq_minutes=15)
    val_f = build_point_in_time_features(val_df, freq_minutes=15)
    test_f = build_point_in_time_features(test_df, freq_minutes=15)

    # Inject a subtle Fan Failure (low CPU, 85°C temp) into test_f
    corrupted = test_f.copy()
    corrupted.loc[5:10, "cpu_pct"] = 20.0
    corrupted.loc[5:10, "temp_c"] = 85.0
    corrupted.loc[5:10, "is_maintenance_window"] = False

    detector = ResidualAnomalyDetector(backend="lightgbm", threshold_quantile=0.99, seed=42)
    detector.fit(train_f, val_f)
    res = detector.predict(corrupted)

    assert res.alerts[5:11].all()
    assert (res.z_scores.loc[5:10, "temp_c"] > res.threshold).all()


def test_isolation_forest_and_static_baseline_smoke() -> None:
    cfg = TimeSplitConfig(total_days=8, train_end_day=5, val_end_day=6, freq_minutes=30)
    df = generate_normal_telemetry(split_config=cfg, seed=9)
    train_df, val_df, test_df = split_normal_telemetry(df, cfg)
    train_f = build_point_in_time_features(train_df, freq_minutes=30)
    val_f = build_point_in_time_features(val_df, freq_minutes=30)
    test_f = build_point_in_time_features(test_df, freq_minutes=30)

    static_scores, static_alerts = StaticThresholdBaseline().predict(test_df)
    assert len(static_scores) == len(test_df)
    assert static_alerts.dtype in (np.int32, np.int64)

    iso = IsolationForestDetector(threshold_quantile=0.99, n_estimators=50, seed=9)
    iso.fit(train_f, val_f)
    iso_scores, iso_alerts = iso.predict(test_f)
    assert len(iso_scores) == len(test_df)
    assert (
        iso_alerts.isin([0, 1]).all()
        if hasattr(iso_alerts, "isin")
        else set(iso_alerts).issubset({0, 1})
    )
