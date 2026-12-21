"""End-to-end CLI pipeline for Zero-Label Telco Router Anomaly Detection & Drift Monitoring.

Runs:
  1. Generate normal 30-day telemetry + strict time-based split (Days 1-20 / 21-25 / 26-30)
  2. Train LightGBM & XGBoost residual detectors + Isolation Forest (normal-only)
  3. Generate 30-day labeled anomaly & drift evaluation scenarios (A-F)
  4. Fit supervised ablation (Scenario A only) to demonstrate unseen-fault blind spot
  5. Evaluate all detectors on Pre-Drift Scenarios A-D and print comparison table
  6. Generate residual + local SHAP explanation for Fan Failure & persist HITL feedback
  7. Run Data Drift (PSI/KS), Concept Drift (healthy residual shift), & Model Drift recovery
  8. Save diagnostic plots and summary CSV to artifacts/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_SEED,
    EVAL_DATA_PATH,
    FEEDBACK_DB_PATH,
    NORMAL_DATA_PATH,
    TimeSplitConfig,
    write_parquet_atomic,
)
from src.drift_monitor import detect_concept_drift, detect_data_drift
from src.evaluate import (
    evaluate_model,
    metrics_to_frame,
    save_drift_timeline_plot,
    save_fan_failure_plot,
    save_model_comparison_plot,
)
from src.explainability import FeedbackStore, explain_alert
from src.generate_anomaly_drift_data import generate_eval_scenarios
from src.generate_normal_data import generate_normal_telemetry, split_normal_telemetry
from src.models.baselines import (
    IsolationForestDetector,
    StaticThresholdBaseline,
    SupervisedAblationDetector,
)
from src.models.features import build_point_in_time_features
from src.models.residual_detector import ResidualAnomalyDetector


def run_pipeline(
    *,
    freq_minutes: int = 5,
    seed: int = DEFAULT_SEED,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> pd.DataFrame:
    """Execute the full zero-label anomaly detection and drift monitoring pipeline."""
    split_cfg = TimeSplitConfig(
        total_days=30, train_end_day=20, val_end_day=25, freq_minutes=freq_minutes
    )

    print("1/7 Generating 30-day normal router telemetry (strict time-based split)...")
    normal_df = generate_normal_telemetry(split_config=split_cfg, seed=seed)
    write_parquet_atomic(normal_df, NORMAL_DATA_PATH)
    train_df, val_df, clean_test_df = split_normal_telemetry(normal_df, split_cfg)
    print(
        f"    Split sizes -> train: {len(train_df):,}, val: {len(val_df):,}, "
        f"clean test: {len(clean_test_df):,}"
    )

    print("2/7 Engineering strictly point-in-time lag/rolling/cyclical features...")
    train_f = build_point_in_time_features(train_df, freq_minutes=freq_minutes)
    val_f = build_point_in_time_features(val_df, freq_minutes=freq_minutes)
    clean_test_f = build_point_in_time_features(clean_test_df, freq_minutes=freq_minutes)

    print("3/7 Training zero-label models on NORMAL DATA ONLY (0 fault labels)...")
    lgb_det = ResidualAnomalyDetector(backend="lightgbm", threshold_quantile=0.995, seed=seed)
    lgb_det.fit(train_f, val_f)

    xgb_det = ResidualAnomalyDetector(backend="xgboost", threshold_quantile=0.995, seed=seed)
    xgb_det.fit(train_f, val_f)

    iso_det = IsolationForestDetector(threshold_quantile=0.995, seed=seed)
    iso_det.fit(train_f, val_f)

    print("4/7 Generating 30-day evaluation stream (Scenarios A-F)...")
    eval_df = generate_eval_scenarios(days=30, freq_minutes=freq_minutes, seed=seed + 100)
    write_parquet_atomic(eval_df, EVAL_DATA_PATH)
    eval_f = build_point_in_time_features(eval_df, freq_minutes=freq_minutes)

    # Align chronological slices on eval_f (days 1-9: A-D, days 10-19: E, days 20-30: F)
    elapsed_days = (eval_f["timestamp"] - eval_f["timestamp"].min()).dt.total_seconds() / 86400.0
    pre_drift_mask = (elapsed_days < 9.0).to_numpy()
    data_drift_mask = ((elapsed_days >= 9.0) & (elapsed_days < 19.0)).to_numpy()
    concept_drift_mask = (elapsed_days >= 19.0).to_numpy()

    pre_drift_f = eval_f.loc[pre_drift_mask].reset_index(drop=True)

    # Supervised ablation trained ONLY on Scenario A known faults + normal train data
    known_faults = pre_drift_f[pre_drift_f["scenario_type"] == "scenario_a_known_fault"]
    ablation = SupervisedAblationDetector(seed=seed)
    ablation.fit(train_f[~train_f["is_maintenance_window"].astype(bool)], known_faults)

    print("5/7 Evaluating detectors on Pre-Drift Scenarios A-D...")
    static_s, static_a = StaticThresholdBaseline().predict(pre_drift_f)
    iso_s, iso_a = iso_det.predict(pre_drift_f)
    sup_s, sup_a = ablation.predict(pre_drift_f)
    lgb_res_pre = lgb_det.predict(pre_drift_f)
    xgb_res_pre = xgb_det.predict(pre_drift_f)

    # Also verify clean holdout test false-alarm rate (Days 26-30 normal only)
    clean_res = lgb_det.predict(clean_test_f)
    clean_fp_rate = float(np.mean(clean_res.alerts == 1))
    print(f"    Clean holdout test (Days 26-30) LightGBM false-alarm rate: {clean_fp_rate:.4%}")

    summary_rows = [
        evaluate_model("Static Threshold", pre_drift_f, static_s, static_a),
        evaluate_model("Isolation Forest", pre_drift_f, iso_s, iso_a),
        evaluate_model("Supervised (Scen A only)", pre_drift_f, sup_s, sup_a),
        evaluate_model("LightGBM Residual", pre_drift_f, lgb_res_pre.scores, lgb_res_pre.alerts),
        evaluate_model("XGBoost Residual", pre_drift_f, xgb_res_pre.scores, xgb_res_pre.alerts),
    ]
    summary_df = metrics_to_frame(summary_rows)
    print("\n=== Pre-Drift Model Comparison (Scenarios A-D) ===")
    print(summary_df.to_string(index=False))

    print("\n6/7 Explaining a flagged Fan Failure (Scenario B) via Residuals + Local SHAP...")
    fan_alert_idx = pre_drift_f.index[
        (pre_drift_f["scenario_type"] == "scenario_b_fan_failure") & (lgb_res_pre.alerts == 1)
    ]
    if len(fan_alert_idx) > 0:
        explanation = explain_alert(lgb_det, pre_drift_f, lgb_res_pre, int(fan_alert_idx[0]))
        print(f"    {explanation.summary}")
        store = FeedbackStore(FEEDBACK_DB_PATH)
        store.record_feedback(
            explanation,
            "TRUE_FAULT",
            root_cause_tag="cooling_fan_failure",
            notes="Verified via IPMI chassis telemetry: fan RPM dropped to 0.",
        )
        gate = store.check_hybrid_promotion_ready()
        print(
            f"    HITL store status: {gate['true_fault_count']} TRUE_FAULT / "
            f"{gate['new_normal_count']} NEW_NORMAL"
        )
        print(f"    Lifecycle action: {gate['recommended_action']}")

    print("\n7/7 Running Drift Monitoring (Data Drift, Concept Drift, Model Drift & Recovery)...")
    lgb_val_res = lgb_det.predict(val_f[~val_f["is_maintenance_window"].astype(bool)])
    lgb_full_before = lgb_det.predict(eval_f)

    # Data Drift check: Scenario E (Days 10-19) vs Training Baseline
    data_drift_reports = detect_data_drift(train_df, eval_f.loc[data_drift_mask])
    drifted_input_metrics = [
        f"{r.metric} (PSI={r.psi:.2f}, {r.severity})" for r in data_drift_reports if r.drifted
    ]
    print(f"    Data Drift (Scenario E vs Train): {', '.join(drifted_input_metrics) or 'none'}")

    # Concept Drift check on healthy rows only: Scenario E vs Scenario F
    res_e = lgb_full_before.signed_residuals.loc[data_drift_mask]
    healthy_e = (eval_f.loc[data_drift_mask, "ground_truth_label"].to_numpy() == 0) & (
        ~eval_f.loc[data_drift_mask, "is_maintenance_window"].to_numpy(dtype=bool)
    )
    concept_e = detect_concept_drift(lgb_val_res.signed_residuals, res_e, healthy_e)
    concept_e_metrics = [r.metric for r in concept_e if r.drifted]
    print(f"    Concept Drift in Scenario E (Data Drift): {concept_e_metrics or 'none'}")

    res_f = lgb_full_before.signed_residuals.loc[concept_drift_mask]
    healthy_f = (eval_f.loc[concept_drift_mask, "ground_truth_label"].to_numpy() == 0) & (
        ~eval_f.loc[concept_drift_mask, "is_maintenance_window"].to_numpy(dtype=bool)
    )
    concept_f = detect_concept_drift(lgb_val_res.signed_residuals, res_f, healthy_f)
    drifted_concept = [
        f"{r.metric} (z_shift={r.mean_shift_z:.2f}, var_ratio={r.var_ratio:.2f})"
        for r in concept_f
        if r.drifted
    ]
    print(f"    Concept Drift in Scenario F (Firmware): {', '.join(drifted_concept) or 'none'}")

    # Demonstrate recovery by retraining LightGBM on first 3 healthy days of Scenario F
    # and recalibrating threshold on next 2 healthy days, then scoring full stream.
    f_slice = eval_f.loc[concept_drift_mask & (eval_f["ground_truth_label"] == 0)].reset_index(
        drop=True
    )
    f_split = int(0.6 * len(f_slice))
    lgb_retrained = ResidualAnomalyDetector(backend="lightgbm", threshold_quantile=0.995, seed=seed)
    lgb_retrained.fit(f_slice.iloc[:f_split], f_slice.iloc[f_split:])
    lgb_full_after = lgb_retrained.predict(eval_f)

    f_before = evaluate_model(
        "LightGBM (Before Retrain)",
        eval_f.loc[concept_drift_mask],
        lgb_full_before.scores[concept_drift_mask],
        lgb_full_before.alerts[concept_drift_mask],
    )
    f_after = evaluate_model(
        "LightGBM (After Retrain)",
        eval_f.loc[concept_drift_mask],
        lgb_full_after.scores[concept_drift_mask],
        lgb_full_after.alerts[concept_drift_mask],
    )
    print("\n=== Model Drift & Recovery in Scenario F (Concept Drift Era) ===")
    print(
        metrics_to_frame([f_before, f_after])[
            ["model_name", "precision", "recall", "f1", "false_alerts_per_router_day"]
        ].to_string(index=False)
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(artifacts_dir / "model_comparison.csv", index=False)
    save_fan_failure_plot(pre_drift_f, lgb_res_pre, artifacts_dir / "fan_failure_residual.png")
    save_model_comparison_plot(summary_df, artifacts_dir / "model_comparison.png")
    save_drift_timeline_plot(
        eval_f,
        lgb_full_before.scores,
        lgb_full_before.threshold,
        lgb_full_after.scores,
        lgb_full_after.threshold,
        artifacts_dir / "drift_timeline.png",
    )
    print(f"\nSaved diagnostic plots and CSV report to {artifacts_dir}/")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Zero-Label Telco Router Anomaly Detection & Drift Guard."
    )
    parser.add_argument(
        "--freq-minutes", type=int, default=5, help="Telemetry sampling interval in minutes."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic random seed.")
    parser.add_argument(
        "--artifacts-dir", type=Path, default=ARTIFACTS_DIR, help="Output directory for plots/CSVs."
    )
    args = parser.parse_args()

    run_pipeline(freq_minutes=args.freq_minutes, seed=args.seed, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()
