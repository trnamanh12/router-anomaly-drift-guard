"""Module 2: Synthetic anomaly & drift scenario generator (strictly for evaluation).

Generates a 30-day evaluation stream containing:
- Scenario A: Known/Obvious fault (off-peak CPU spike + packet loss + latency)
- Scenario B: Subtle multivariate fault (Fan Failure: low CPU, 85°C temperature)
- Scenario C: Unseen/Novel fault (12h monotonic RAM leak + silent latency jitter)
- Scenario D: False-alarm trap (healthy 20:00 peak load + Sunday 02:00 maintenance)
- Scenario E: Data drift (new office building doubles baseline traffic + +8°C ambient)
- Scenario F: Concept drift (firmware alters CPU/traffic/temperature physics)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_SEED,
    EVAL_DATA_PATH,
    validate_telemetry_frame,
    write_parquet_atomic,
)
from src.generate_normal_data import (
    DEFAULT_FLEET,
    RouterProfile,
    generate_router_baseline,
)


def _day_offset(timestamps: pd.Series, start_ts: pd.Timestamp) -> np.ndarray:
    """Return continuous elapsed days since start_ts."""
    return (timestamps - start_ts).dt.total_seconds().to_numpy() / 86400.0


def _inject_scenarios_for_router(
    profile: RouterProfile,
    timestamps: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Build baseline with explicit drift regimes and inject labeled fault windows."""
    start_ts = timestamps[0]
    days = _day_offset(pd.Series(timestamps), start_ts)

    # Smooth Data Drift (Scenario E): starting Day 10, new office building ramps traffic up to 1.85x
    # and raises ambient room temperature +8°C while router remains healthy.
    data_drift_ramp = np.clip((days - 9.0) / 1.0, 0.0, 1.0)
    traffic_mult = 1.0 + 0.85 * data_drift_ramp
    ambient_drift_c = 8.0 * data_drift_ramp

    df = generate_router_baseline(
        profile=profile,
        timestamps=timestamps,
        rng=rng,
        traffic_multiplier=traffic_mult,
        ambient_drift_c=ambient_drift_c,
    )

    df["ground_truth_label"] = 0
    df["scenario_type"] = "normal"

    hours = (df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0).to_numpy()

    # Tag base drift regimes first (healthy rows under shifted distributions).
    data_drift_mask = (days >= 9.0) & (days < 19.0)
    concept_drift_mask = days >= 19.0
    df.loc[data_drift_mask, "scenario_type"] = "scenario_e_data_drift"
    df.loc[concept_drift_mask, "scenario_type"] = "scenario_f_concept_drift"

    # Scenario F — Concept Drift (Days 20-30): firmware update changes CPU efficiency and
    # thermal curve slope so old regression model systematically mispredicts healthy telemetry.
    if concept_drift_mask.any():
        idx = np.flatnonzero(concept_drift_mask)
        maint_c = df["is_maintenance_window"].to_numpy()[idx]
        # New firmware cuts CPU per Mbps by 28% and shifts thermal curve +13°C steeper.
        new_cpu = np.where(
            maint_c,
            df["cpu_pct"].to_numpy()[idx],
            np.clip(
                7.5 + 0.062 * df["traffic_mbps"].to_numpy()[idx] + rng.normal(0.0, 1.4, len(idx)),
                2.0,
                96.0,
            ),
        )
        new_temp = np.clip(
            df["temp_c"].to_numpy()[idx] + 13.5 + 0.14 * new_cpu + rng.normal(0.0, 0.5, len(idx)),
            20.0,
            105.0,
        )
        df.loc[idx, "cpu_pct"] = np.round(new_cpu, 3)
        df.loc[idx, "temp_c"] = np.round(new_temp, 3)

    # Scenario D — False-Alarm Traps (Days 1-9 healthy high peaks & maintenance windows)
    peak_trap_mask = (
        (days < 9.0) & (hours >= 20.0) & (hours < 22.0) & (~df["is_maintenance_window"])
    )
    df.loc[peak_trap_mask, "scenario_type"] = "scenario_d_peak_load"
    maint_trap_mask = df["is_maintenance_window"].to_numpy()
    df.loc[maint_trap_mask, "scenario_type"] = "scenario_d_maintenance"

    # Scenario A — Known/Obvious Faults: Day 4 (03:00-04:00) & Day 5 (03:00-04:00)
    # Off-peak CPU spike + high packet loss + latency spike.
    for fault_day in (3, 4):
        mask_a = (days >= fault_day) & (days < fault_day + 1) & (hours >= 3.0) & (hours < 4.0)
        idx_a = np.flatnonzero(mask_a)
        if len(idx_a):
            df.loc[idx_a, "cpu_pct"] = np.round(
                np.clip(93.0 + rng.normal(0.0, 2.0, len(idx_a)), 86.0, 99.5), 3
            )
            df.loc[idx_a, "packet_loss_pct"] = np.round(
                np.clip(8.5 + rng.normal(0.0, 1.5, len(idx_a)), 3.0, 25.0), 4
            )
            df.loc[idx_a, "latency_ms"] = np.round(
                np.clip(
                    df.loc[idx_a, "latency_ms"] + 65.0 + rng.normal(0.0, 6.0, len(idx_a)),
                    40.0,
                    250.0,
                ),
                3,
            )
            df.loc[idx_a, "ground_truth_label"] = 1
            df.loc[idx_a, "scenario_type"] = "scenario_a_known_fault"

    # Scenario B — Subtle Multivariate Fault (Fan Failure): Days 6 & 7 (03:00-05:00, 04:00-06:00)
    # CPU stays low/normal (~20%), while temp_c climbs to 85°C over 30 minutes.
    for fault_day, start_h, end_h in ((5, 3.0, 5.0), (6, 4.0, 6.0)):
        mask_b = (days >= fault_day) & (days < fault_day + 1) & (hours >= start_h) & (hours < end_h)
        idx_b = np.flatnonzero(mask_b)
        if len(idx_b):
            n_b = len(idx_b)
            ramp_steps = min(6, n_b)  # 6 * 5 min = 30 minutes
            ramp = np.ones(n_b)
            ramp[:ramp_steps] = np.linspace(0.2, 1.0, ramp_steps)
            low_cpu = np.clip(20.0 + rng.normal(0.0, 1.2, n_b), 14.0, 26.0)
            target_temp = 40.0 + 45.0 * ramp + rng.normal(0.0, 0.8, n_b)
            df.loc[idx_b, "cpu_pct"] = np.round(low_cpu, 3)
            df.loc[idx_b, "temp_c"] = np.round(np.clip(target_temp, 35.0, 95.0), 3)
            df.loc[idx_b, "ground_truth_label"] = 1
            df.loc[idx_b, "scenario_type"] = "scenario_b_fan_failure"

    # Scenario C — Unseen/Novel Fault (Memory Leak + Silent Latency Creep): Day 8 (00:00-14:00)
    # Slow monotonic RAM creep over 12 hours followed by silent latency jitter without CPU spikes.
    mask_c = (days >= 7.0) & (days < 7.5 + 2.0 / 24.0)  # 14 hours on Day 8
    idx_c = np.flatnonzero(mask_c)
    if len(idx_c):
        n_c = len(idx_c)
        leak_curve = np.linspace(0.0, 34.0, n_c) + rng.normal(0.0, 0.4, n_c)
        ram_leaked = np.clip(df.loc[idx_c, "ram_pct"].to_numpy() + leak_curve, 0.0, 99.0)
        # Latency jitter begins in second half of the leak without touching CPU.
        jitter_start = n_c // 2
        lat_jitter = np.zeros(n_c)
        lat_jitter[jitter_start:] = np.linspace(4.0, 26.0, n_c - jitter_start) + rng.uniform(
            0.0, 9.0, n_c - jitter_start
        )
        df.loc[idx_c, "ram_pct"] = np.round(ram_leaked, 3)
        df.loc[idx_c, "latency_ms"] = np.round(
            np.clip(df.loc[idx_c, "latency_ms"].to_numpy() + lat_jitter, 1.0, 250.0), 3
        )
        # Label as anomalous once leak becomes meaningful (> +6% RAM or jitter active).
        active = (leak_curve >= 6.0) | (lat_jitter >= 4.0)
        df.loc[idx_c[active], "ground_truth_label"] = 1
        df.loc[idx_c[active], "scenario_type"] = "scenario_c_memory_leak"

    # Inject brief fault probes inside Data Drift (Day 15) and Concept Drift (Day 25) eras
    # so Model Drift recall/precision can be measured before and after retraining.
    for probe_day, tag in ((14, "post_data_drift_fault"), (24, "post_concept_drift_fault")):
        mask_p = (days >= probe_day) & (days < probe_day + 1) & (hours >= 3.0) & (hours < 4.5)
        idx_p = np.flatnonzero(mask_p)
        if len(idx_p):
            df.loc[idx_p, "cpu_pct"] = np.round(
                np.clip(22.0 + rng.normal(0.0, 1.0, len(idx_p)), 16.0, 28.0), 3
            )
            df.loc[idx_p, "temp_c"] = np.round(
                np.clip(88.0 + rng.normal(0.0, 1.0, len(idx_p)), 82.0, 96.0), 3
            )
            df.loc[idx_p, "packet_loss_pct"] = np.round(
                np.clip(4.5 + rng.normal(0.0, 0.8, len(idx_p)), 1.5, 15.0), 4
            )
            df.loc[idx_p, "ground_truth_label"] = 1
            df.loc[idx_p, "scenario_type"] = tag

    return df


def generate_eval_scenarios(
    days: int = 30,
    freq_minutes: int = 5,
    fleet: tuple[RouterProfile, ...] = DEFAULT_FLEET,
    seed: int = DEFAULT_SEED + 100,
    start_timestamp: str = "2026-02-04 00:00:00",  # Immediately after 30-day normal_train
) -> pd.DataFrame:
    """Generate the full 30-day labeled evaluation stream for Scenarios A-F."""
    if days <= 0 or freq_minutes <= 0:
        raise ValueError("days and freq_minutes must be positive")

    periods = int(days * 24 * 60 / freq_minutes)
    timestamps = pd.date_range(start=start_timestamp, periods=periods, freq=f"{freq_minutes}min")
    rng = np.random.default_rng(seed)

    frames = [_inject_scenarios_for_router(profile, timestamps, rng) for profile in fleet]
    df = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["router_id", "timestamp"])
        .reset_index(drop=True)
    )
    validate_telemetry_frame(df, require_labels=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic anomaly & drift evaluation scenarios."
    )
    parser.add_argument("--output", type=Path, default=EVAL_DATA_PATH)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--freq-minutes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED + 100)
    args = parser.parse_args()

    df = generate_eval_scenarios(days=args.days, freq_minutes=args.freq_minutes, seed=args.seed)
    out = write_parquet_atomic(df, args.output)
    counts = df["scenario_type"].value_counts().to_dict()
    print(f"Wrote {len(df):,} evaluation rows to {out}")
    print(f"Scenario counts: {counts}")


if __name__ == "__main__":
    main()
