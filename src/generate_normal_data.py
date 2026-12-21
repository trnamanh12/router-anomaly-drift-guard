"""Module 1: Deterministic synthetic normal Telco router telemetry generator.

Generates realistic 5-minute multivariate telemetry over 30 days of normal
operation with diurnal/weekly seasonality, causal physical correlations,
thermal lag, nonlinear saturation latency, and scheduled maintenance windows.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_SEED,
    NORMAL_DATA_PATH,
    TELEMETRY_COLUMNS,
    TimeSplitConfig,
    validate_telemetry_frame,
    write_parquet_atomic,
)


@dataclass(frozen=True)
class RouterProfile:
    """Per-router baseline hardware/location offset."""

    router_id: str
    traffic_scale: float
    ambient_offset_c: float
    ram_baseline_pct: float
    base_latency_ms: float


DEFAULT_FLEET: tuple[RouterProfile, ...] = (
    RouterProfile(
        router_id="rtr-edge-01",
        traffic_scale=1.0,
        ambient_offset_c=0.0,
        ram_baseline_pct=50.0,
        base_latency_ms=8.0,
    ),
    RouterProfile(
        router_id="rtr-edge-02",
        traffic_scale=0.92,
        ambient_offset_c=1.5,
        ram_baseline_pct=53.0,
        base_latency_ms=9.2,
    ),
)

MAX_LINK_CAPACITY_MBPS: float = 1000.0


def _diurnal_traffic_factor(hour_of_day: np.ndarray, is_weekend: np.ndarray) -> np.ndarray:
    """Compute normalized daily traffic shape with morning ramp and 20:00-22:00 streaming peak."""
    # Quiet overnight floor around 03:00-05:00
    base = 0.20
    # Morning/afternoon business ramp centered around 13:00
    work_bump = 0.42 * np.exp(-0.5 * ((hour_of_day - 13.0) / 3.8) ** 2)
    # Evening live-streaming peak centered at 20:45 (pushes CPU to ~82-88% healthy)
    evening_peak = 0.68 * np.exp(-0.5 * ((hour_of_day - 20.75) / 1.8) ** 2)
    # Mild weekend shift: lower business load, slightly stronger streaming peak
    factor = (
        base
        + np.where(is_weekend, 0.72 * work_bump, work_bump)
        + np.where(is_weekend, 1.08 * evening_peak, evening_peak)
    )
    return np.clip(factor, 0.12, 1.05)


def _compute_thermal_lag(target_temp: np.ndarray, alpha: float = 0.18) -> np.ndarray:
    """Apply first-order thermal inertia (exponential moving average) over time."""
    temp = np.empty_like(target_temp)
    temp[0] = target_temp[0]
    for idx in range(1, len(target_temp)):
        temp[idx] = (1.0 - alpha) * temp[idx - 1] + alpha * target_temp[idx]
    return temp


def compute_healthy_physics(
    traffic_mbps: np.ndarray,
    hour_of_day: np.ndarray,
    profile: RouterProfile,
    rng: np.random.Generator,
    *,
    ambient_drift_c: float | np.ndarray = 0.0,
    cpu_slope: float = 0.088,
    temp_cpu_slope: float = 0.34,
    temp_intercept_c: float = 31.0,
) -> dict[str, np.ndarray]:
    """Generate causally coupled router metrics from traffic and diurnal context.

    Centralized physics function reused by Module 2 so Data Drift and Concept Drift
    mutate explicit physical parameters cleanly.
    """
    n = len(traffic_mbps)
    # CPU scales with traffic (0..900 Mbps -> ~8..87% healthy CPU)
    cpu_mean = 7.5 + cpu_slope * traffic_mbps
    cpu_pct = np.clip(cpu_mean + rng.normal(0.0, 1.6, size=n), 2.0, 96.0)

    # Ambient room temperature peaks mid-afternoon (~14:30) and cools overnight (~04:00)
    ambient_c = (
        22.0
        + profile.ambient_offset_c
        + ambient_drift_c
        + 3.0 * np.sin(2.0 * np.pi * (hour_of_day - 8.5) / 24.0)
    )
    # Steady-state chip temperature before heat-sink thermal lag
    equilibrium_temp = (
        temp_intercept_c
        - 22.0
        + ambient_c
        + temp_cpu_slope * cpu_pct
        + rng.normal(0.0, 0.5, size=n)
    )
    temp_c = np.clip(_compute_thermal_lag(equilibrium_temp, alpha=0.18), 18.0, 105.0)

    # RAM stays stable with gentle correlation to active traffic sessions
    ram_pct = np.clip(
        profile.ram_baseline_pct + 0.008 * traffic_mbps + rng.normal(0.0, 0.9, size=n),
        15.0,
        98.0,
    )

    # Nonlinear queuing latency near link saturation
    utilization = np.clip(traffic_mbps / MAX_LINK_CAPACITY_MBPS, 0.0, 0.98)
    latency_mean = profile.base_latency_ms + 3.5 * utilization + 10.0 * (utilization**4)
    latency_ms = np.clip(latency_mean + rng.normal(0.0, 0.45, size=n), 1.0, 250.0)

    # Packet loss remains tiny under healthy load, nudging up slightly near saturation
    loss_mean = 0.03 + 0.25 * (utilization**5)
    packet_loss_pct = np.clip(loss_mean + rng.exponential(0.018, size=n), 0.0, 100.0)

    return {
        "cpu_pct": cpu_pct,
        "ram_pct": ram_pct,
        "temp_c": temp_c,
        "packet_loss_pct": packet_loss_pct,
        "latency_ms": latency_ms,
    }


def build_maintenance_mask(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Scheduled weekly firmware maintenance: Sunday 02:00-02:30."""
    return np.asarray(
        (timestamps.day_of_week == 6) & (timestamps.hour == 2) & (timestamps.minute < 30),
        dtype=bool,
    )


def generate_router_baseline(
    profile: RouterProfile,
    timestamps: pd.DatetimeIndex,
    rng: np.random.Generator,
    *,
    traffic_multiplier: float | np.ndarray = 1.0,
    ambient_drift_c: float | np.ndarray = 0.0,
    cpu_slope: float = 0.088,
    temp_cpu_slope: float = 0.34,
    temp_intercept_c: float = 31.0,
) -> pd.DataFrame:
    """Generate a single router's normal baseline telemetry over `timestamps`."""
    hour_of_day = (timestamps.hour + timestamps.minute / 60.0).to_numpy(dtype=float)
    is_weekend = np.asarray(timestamps.day_of_week >= 5, dtype=bool)
    maint_mask = build_maintenance_mask(timestamps)

    diurnal = _diurnal_traffic_factor(hour_of_day, is_weekend)
    base_traffic = 820.0 * profile.traffic_scale * diurnal * traffic_multiplier
    traffic_mbps = np.clip(base_traffic + rng.normal(0.0, 18.0, size=len(timestamps)), 5.0, 2000.0)

    # During scheduled maintenance, traffic drops to near zero before computing coupled physics.
    traffic_mbps = np.where(
        maint_mask, np.clip(rng.normal(2.0, 0.8, size=len(timestamps)), 0.0, 8.0), traffic_mbps
    )

    metrics = compute_healthy_physics(
        traffic_mbps=traffic_mbps,
        hour_of_day=hour_of_day,
        profile=profile,
        rng=rng,
        ambient_drift_c=ambient_drift_c,
        cpu_slope=cpu_slope,
        temp_cpu_slope=temp_cpu_slope,
        temp_intercept_c=temp_intercept_c,
    )

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "router_id": profile.router_id,
            "cpu_pct": np.round(metrics["cpu_pct"], 3),
            "ram_pct": np.round(metrics["ram_pct"], 3),
            "temp_c": np.round(metrics["temp_c"], 3),
            "traffic_mbps": np.round(traffic_mbps, 3),
            "packet_loss_pct": np.round(metrics["packet_loss_pct"], 4),
            "latency_ms": np.round(metrics["latency_ms"], 3),
            "is_maintenance_window": maint_mask.astype(bool),
        }
    )
    return frame[list(TELEMETRY_COLUMNS)]


DEFAULT_SPLIT_CONFIG: TimeSplitConfig = TimeSplitConfig()


def generate_normal_telemetry(
    split_config: TimeSplitConfig = DEFAULT_SPLIT_CONFIG,
    fleet: tuple[RouterProfile, ...] = DEFAULT_FLEET,
    seed: int = DEFAULT_SEED,
    start_timestamp: str = "2026-01-05 00:00:00",  # Monday
) -> pd.DataFrame:
    """Generate deterministic normal-only telemetry for all routers in `fleet`."""
    if split_config.total_days <= 0 or split_config.freq_minutes <= 0:
        raise ValueError("total_days and freq_minutes must be positive")
    if not (0 < split_config.train_end_day < split_config.val_end_day < split_config.total_days):
        raise ValueError(
            "Split boundaries must satisfy 0 < train_end_day < val_end_day < total_days"
        )

    periods = int(split_config.total_days * 24 * 60 / split_config.freq_minutes)
    timestamps = pd.date_range(
        start=start_timestamp, periods=periods, freq=f"{split_config.freq_minutes}min"
    )
    rng = np.random.default_rng(seed)

    frames = [generate_router_baseline(profile, timestamps, rng) for profile in fleet]
    df = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["router_id", "timestamp"])
        .reset_index(drop=True)
    )
    validate_telemetry_frame(df)
    return df


def split_normal_telemetry(
    df: pd.DataFrame,
    split_config: TimeSplitConfig = DEFAULT_SPLIT_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict chronological split (Days 1-20 train, Days 21-25 val, Days 26-30 test)."""
    validate_telemetry_frame(df)
    start_ts = df["timestamp"].min()
    train_cutoff = start_ts + pd.Timedelta(days=split_config.train_end_day)
    val_cutoff = start_ts + pd.Timedelta(days=split_config.val_end_day)

    train_df = df[df["timestamp"] < train_cutoff].copy().reset_index(drop=True)
    val_df = (
        df[(df["timestamp"] >= train_cutoff) & (df["timestamp"] < val_cutoff)]
        .copy()
        .reset_index(drop=True)
    )
    test_df = df[df["timestamp"] >= val_cutoff].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic normal Telco router telemetry."
    )
    parser.add_argument("--output", type=Path, default=NORMAL_DATA_PATH)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--freq-minutes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    cfg = TimeSplitConfig(total_days=args.days, freq_minutes=args.freq_minutes)
    df = generate_normal_telemetry(split_config=cfg, seed=args.seed)
    out = write_parquet_atomic(df, args.output)
    print(f"Wrote {len(df):,} normal telemetry rows to {out}")


if __name__ == "__main__":
    main()
