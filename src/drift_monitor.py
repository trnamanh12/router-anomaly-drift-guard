"""Module 5a: Automated Data Drift and Concept Drift monitoring.

Distinguishes:
- Data Drift (Covariate Shift): input metric distributions shift (PSI / KS test)
  while physical relationships remain valid.
- Concept Drift: prediction residuals (`actual - predicted`) on confirmed healthy
  telemetry shift significantly in mean or variance, indicating changed physics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from src.config import NUMERIC_METRICS, TARGET_METRICS

Severity = Literal["none", "moderate", "severe"]


@dataclass(frozen=True)
class DataDriftReport:
    """Per-metric covariate shift summary using PSI and two-sample KS test."""

    metric: str
    psi: float
    ks_stat: float
    ks_pvalue: float
    severity: Severity
    drifted: bool


@dataclass(frozen=True)
class ConceptDriftReport:
    """Per-target residual shift summary evaluated strictly on confirmed healthy data."""

    metric: str
    baseline_mean: float
    current_mean: float
    baseline_std: float
    current_std: float
    mean_shift_z: float
    var_ratio: float
    drifted: bool


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays.

    Standard AIOps interpretation:
    - PSI < 0.10: no meaningful shift
    - 0.10 <= PSI < 0.20: moderate shift (watch)
    - PSI >= 0.20: severe shift (recalibration / review)
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("PSI inputs must be non-empty")

    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        return 0.0
    # Extend outer edges so out-of-range production values fall into end bins.
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_hist / ref_hist.sum(), eps, None)
    cur_pct = np.clip(cur_hist / cur_hist.sum(), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    metrics: tuple[str, ...] = NUMERIC_METRICS,
    psi_moderate: float = 0.10,
    psi_severe: float = 0.20,
    ks_alpha: float = 0.01,
) -> list[DataDriftReport]:
    """Compare production feature distributions against training baseline (PSI + KS)."""
    ref_clean = reference_df[~reference_df["is_maintenance_window"].astype(bool)]
    cur_clean = current_df[~current_df["is_maintenance_window"].astype(bool)]
    if ref_clean.empty or cur_clean.empty:
        raise ValueError("Reference and current frames must contain non-maintenance rows")

    reports: list[DataDriftReport] = []
    for metric in metrics:
        ref_vals = ref_clean[metric].to_numpy(dtype=float)
        cur_vals = cur_clean[metric].to_numpy(dtype=float)
        psi_val = compute_psi(ref_vals, cur_vals)
        ks_res = stats.ks_2samp(ref_vals, cur_vals)

        if psi_val >= psi_severe:
            severity: Severity = "severe"
        elif psi_val >= psi_moderate:
            severity = "moderate"
        else:
            severity = "none"

        drifted = (psi_val >= psi_severe) or (psi_val >= psi_moderate and ks_res.pvalue < ks_alpha)
        reports.append(
            DataDriftReport(
                metric=metric,
                psi=round(psi_val, 4),
                ks_stat=round(float(ks_res.statistic), 4),
                ks_pvalue=float(ks_res.pvalue),
                severity=severity,
                drifted=bool(drifted),
            )
        )
    return reports


def detect_concept_drift(
    baseline_residuals: pd.DataFrame,
    current_residuals: pd.DataFrame,
    current_healthy_mask: np.ndarray,
    *,
    metrics: tuple[str, ...] = TARGET_METRICS,
    mean_shift_threshold: float = 1.5,
    var_ratio_threshold: float = 2.0,
) -> list[ConceptDriftReport]:
    """Detect Concept Drift via residual mean/variance shifts on confirmed healthy rows."""
    healthy_mask = np.asarray(current_healthy_mask, dtype=bool)
    cur_healthy = current_residuals.loc[healthy_mask]
    if baseline_residuals.empty or cur_healthy.empty:
        raise ValueError("Baseline and current healthy residuals must be non-empty")

    reports: list[ConceptDriftReport] = []
    for metric in metrics:
        base_r = baseline_residuals[metric].to_numpy(dtype=float)
        cur_r = cur_healthy[metric].to_numpy(dtype=float)

        b_mean = float(np.mean(base_r))
        c_mean = float(np.mean(cur_r))
        b_std = max(float(np.std(base_r, ddof=1)), 1e-4)
        c_std = max(float(np.std(cur_r, ddof=1)), 1e-4)

        mean_shift_z = abs(c_mean - b_mean) / b_std
        var_ratio = (c_std**2) / (b_std**2)
        drifted = (mean_shift_z >= mean_shift_threshold) or (var_ratio >= var_ratio_threshold)

        reports.append(
            ConceptDriftReport(
                metric=metric,
                baseline_mean=round(b_mean, 4),
                current_mean=round(c_mean, 4),
                baseline_std=round(b_std, 4),
                current_std=round(c_std, 4),
                mean_shift_z=round(mean_shift_z, 3),
                var_ratio=round(var_ratio, 3),
                drifted=bool(drifted),
            )
        )
    return reports
