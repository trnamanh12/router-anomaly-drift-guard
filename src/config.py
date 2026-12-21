"""Shared domain constants, telemetry schema, split configs, and atomic I/O helpers."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TELEMETRY_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "router_id",
    "cpu_pct",
    "ram_pct",
    "temp_c",
    "traffic_mbps",
    "packet_loss_pct",
    "latency_ms",
    "is_maintenance_window",
)

NUMERIC_METRICS: tuple[str, ...] = (
    "cpu_pct",
    "ram_pct",
    "temp_c",
    "traffic_mbps",
    "packet_loss_pct",
    "latency_ms",
)

# Metrics modeled via self-supervised cross-metric regression.
TARGET_METRICS: tuple[str, ...] = (
    "temp_c",
    "cpu_pct",
    "latency_ms",
    "ram_pct",
    "packet_loss_pct",
)

DEFAULT_SEED: int = 42
DATA_DIR: Path = Path("data")
ARTIFACTS_DIR: Path = Path("artifacts")
NORMAL_DATA_PATH: Path = DATA_DIR / "normal_train.parquet"
EVAL_DATA_PATH: Path = DATA_DIR / "eval_scenarios.parquet"
FEEDBACK_DB_PATH: Path = DATA_DIR / "hitl_feedback.sqlite"


@dataclass(frozen=True)
class TimeSplitConfig:
    """Strict chronological split boundaries (zero shuffling)."""

    total_days: int = 30
    train_end_day: int = 20  # Days 1-20: model training (normal only)
    val_end_day: int = 25  # Days 21-25: threshold calibration (normal only)
    # Days 26-30: clean holdout test (normal only)
    freq_minutes: int = 5


def validate_telemetry_frame(df: pd.DataFrame, *, require_labels: bool = False) -> None:
    """Validate schema and basic invariants at module boundaries (Poison Input gate)."""
    required = list(TELEMETRY_COLUMNS)
    if require_labels:
        required.extend(["ground_truth_label", "scenario_type"])

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Telemetry frame missing required columns: {missing}")
    if df.empty:
        raise ValueError("Telemetry frame must not be empty")
    if df[list(NUMERIC_METRICS)].isna().any().any():
        raise ValueError("Telemetry frame contains NaN values in numeric metrics")


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> Path:
    """Write a DataFrame to Parquet atomically via temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".parquet.tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False)
        with tmp_path.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return path
