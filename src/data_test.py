"""Colocated tests for Module 1 (normal telemetry) and Module 2 (anomaly/drift)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import TELEMETRY_COLUMNS, TimeSplitConfig, validate_telemetry_frame
from src.generate_anomaly_drift_data import generate_eval_scenarios
from src.generate_normal_data import generate_normal_telemetry, split_normal_telemetry


def test_normal_telemetry_schema_and_determinism() -> None:
    cfg = TimeSplitConfig(total_days=10, train_end_day=6, val_end_day=8, freq_minutes=15)
    df1 = generate_normal_telemetry(split_config=cfg, seed=7)
    df2 = generate_normal_telemetry(split_config=cfg, seed=7)

    assert list(df1.columns) == list(TELEMETRY_COLUMNS)
    pd.testing.assert_frame_equal(df1, df2)
    assert df1["is_maintenance_window"].any()


def test_strict_chronological_split_has_no_overlap() -> None:
    cfg = TimeSplitConfig(total_days=10, train_end_day=6, val_end_day=8, freq_minutes=30)
    df = generate_normal_telemetry(split_config=cfg, seed=42)
    train_df, val_df, test_df = split_normal_telemetry(df, cfg)

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert train_df["timestamp"].max() < val_df["timestamp"].min()
    assert val_df["timestamp"].max() < test_df["timestamp"].min()


def test_eval_scenarios_contain_all_required_tags() -> None:
    eval_df = generate_eval_scenarios(days=30, freq_minutes=10, seed=123)
    tags = set(eval_df["scenario_type"].unique())
    expected = {
        "scenario_a_known_fault",
        "scenario_b_fan_failure",
        "scenario_c_memory_leak",
        "scenario_d_peak_load",
        "scenario_d_maintenance",
        "scenario_e_data_drift",
        "scenario_f_concept_drift",
    }
    assert expected.issubset(tags)

    fan_rows = eval_df[eval_df["scenario_type"] == "scenario_b_fan_failure"]
    assert fan_rows["cpu_pct"].max() < 30.0
    assert fan_rows["temp_c"].max() > 80.0


def test_poison_input_validation_rejects_empty_and_missing_cols() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_telemetry_frame(pd.DataFrame({"timestamp": []}))
    empty = pd.DataFrame(columns=list(TELEMETRY_COLUMNS))
    with pytest.raises(ValueError, match="must not be empty"):
        validate_telemetry_frame(empty)
