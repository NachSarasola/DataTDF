"""Orchestrator for essential model validation.

Runs core validations and generates an integrated report:
1. Factor selection (Bai-Ng + scree plot)
2. Stationarity (ADF tests)
3. Block assignment (correlation-based)
4. AR order selection (AIC/BIC)
5. Indicator quality (R² per indicator)
6. Weight validation (IIBB vs empirical covariance)

Outputs:
    data/analytics/model_validation_report.json
    data/analytics/model_validation_summary.csv
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tdf_pipeline.validation.factor_selection import bai_ng_criteria
from tdf_pipeline.validation.stationarity_tests import run_adf_tests
from tdf_pipeline.validation.block_validation import validate_block_assignments
from tdf_pipeline.validation.factor_dynamics import select_ar_order, validate_base_period
from tdf_pipeline.validation.indicator_quality import compute_indicator_r_squared
from tdf_pipeline.validation.weight_validation import run as run_weight_validation

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"


def run() -> dict:
    """Run all validation modules and generate integrated report."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Load data
    indicators_path = ANALYTICS / "indicators_m.parquet"
    factors_path = ANALYTICS / "imaef_monthly.parquet"
    pgb_path = ANALYTICS / "target_pgb_annual.parquet"
    meta_path = ANALYTICS / "modeling_transforms.csv"

    required = [indicators_path, factors_path, pgb_path, meta_path]
    missing = [p for p in required if not p.exists()]
    if missing:
        logger.error(f"Missing files: {missing}. Run full pipeline first.")
        return {}

    indicators = pd.read_parquet(indicators_path)
    factors = pd.read_parquet(factors_path)
    pgb_annual = pd.read_parquet(pgb_path)
    meta = pd.read_csv(meta_path)

    report = {}

    # 1. Factor selection
    logger.info("=== 1. Factor Selection ===")
    fs_df = bai_ng_criteria(indicators, max_factors=6)
    fs_df.to_csv(ANALYTICS / "factor_selection.csv", index=False)
    var_3f = float(fs_df.loc[fs_df["k"] == 3, "variance_explained_pct"].values[0])
    report["factor_selection"] = {
        "variance_explained_3f": var_3f,
        "recommendation": "k=3 justified by economic structure (3 blocks) and scree elbow",
    }
    logger.info(f"3 factors explain {var_3f:.1f}% of variance")

    # 2. Stationarity
    logger.info("=== 2. Stationarity Tests ===")
    adf_df = run_adf_tests(indicators)
    adf_df.to_csv(ANALYTICS / "stationarity_tests.csv", index=False)
    n_stationary = int(adf_df["stationary"].sum())
    n_total = int(adf_df["stationary"].notna().sum())
    non_stationary = adf_df[~adf_df["stationary"] & adf_df["stationary"].notna()]["series"].tolist()
    report["stationarity"] = {
        "n_stationary": n_stationary,
        "n_total": n_total,
        "non_stationary_series": non_stationary,
    }
    logger.info(f"Stationary: {n_stationary}/{n_total}")

    # 3. Block assignment
    logger.info("=== 3. Block Assignment ===")
    block_df = validate_block_assignments(factors, indicators, meta)
    block_df.to_csv(ANALYTICS / "block_validation.csv", index=False)
    if not block_df.empty:
        n_correct = int(block_df["correctly_assigned"].sum())
        n_total_block = len(block_df)
        report["block_validation"] = {
            "n_correct": n_correct,
            "n_total": n_total_block,
            "misassignment_rate": round(1 - n_correct / n_total_block, 3),
        }
        logger.info(f"Correctly assigned: {n_correct}/{n_total_block}")

    # 4. AR order
    logger.info("=== 4. AR Order Selection ===")
    ar_df = select_ar_order(factors, max_order=4)
    ar_df.to_csv(ANALYTICS / "factor_ar_orders.csv", index=False)
    ar_summary = {}
    for col in ar_df["factor"].unique():
        factor_rows = ar_df[ar_df["factor"] == col]
        if not factor_rows.empty:
            aic_rows = factor_rows[factor_rows["optimal_aic"]]
            bic_rows = factor_rows[factor_rows["optimal_bic"]]
            best_aic = int(aic_rows["ar_order"].iloc[0]) if not aic_rows.empty else 1
            best_bic = int(bic_rows["ar_order"].iloc[0]) if not bic_rows.empty else 1
            ar_summary[col] = {"aic_order": best_aic, "bic_order": best_bic}
    report["ar_order"] = ar_summary
    logger.info(f"AR orders: {ar_summary}")

    # 5. Indicator quality
    logger.info("=== 5. Indicator Quality ===")
    quality_df = compute_indicator_r_squared(factors, indicators, meta)
    quality_df.to_csv(ANALYTICS / "indicator_quality.csv", index=False)
    if not quality_df.empty:
        n_low = int(quality_df["low_informational_content"].sum())
        report["indicator_quality"] = {
            "n_assessed": len(quality_df),
            "n_low_content": n_low,
            "mean_r_squared": round(float(quality_df["r_squared"].mean()), 4),
        }
        logger.info(f"Low content: {n_low}/{len(quality_df)}")

    # 6. Weight validation
    logger.info("=== 6. Weight Validation ===")
    weight_df = run_weight_validation()
    if not weight_df.empty:
        cols = [c for c in ["iibb_weight", "ridge_weight", "hybrid_vs_iibb_pp"] if c in weight_df.columns]
        report["weight_validation"] = {
            "ridge_r_squared": round(float(weight_df.attrs.get("ridge_r_squared", float("nan"))), 4),
            "weights": weight_df.set_index("block")[cols].to_dict("index") if cols else {},
        }

    # Save report
    report_path = ANALYTICS / "model_validation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Saved report to {report_path}")

    # Save summary
    summary_rows = [
        {"module": "factor_selection", "metric": "variance_explained_3f", "value": var_3f, "threshold": "50", "status": "PASS" if var_3f >= 50 else "REVIEW"},
        {"module": "stationarity", "metric": "stationary_ratio", "value": round(n_stationary / max(n_total, 1), 3), "threshold": "0.70", "status": "PASS" if n_stationary / max(n_total, 1) >= 0.70 else "REVIEW"},
    ]
    bv = report.get("block_validation", {})
    if bv:
        summary_rows.append({
            "module": "block_validation", "metric": "correct_assignment_rate",
            "value": round(bv.get("n_correct", 0) / max(bv.get("n_total", 1), 1), 3),
            "threshold": "0.50", "status": "PASS" if bv.get("n_correct", 0) / max(bv.get("n_total", 1), 1) >= 0.50 else "REVIEW",
        })
    iq = report.get("indicator_quality", {})
    if iq:
        summary_rows.append({
            "module": "indicator_quality", "metric": "low_content_ratio",
            "value": round(iq.get("n_low_content", 0) / max(iq.get("n_assessed", 1), 1), 3),
            "threshold": "0.30", "status": "PASS" if iq.get("n_low_content", 0) / max(iq.get("n_assessed", 1), 1) <= 0.30 else "REVIEW",
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(ANALYTICS / "model_validation_summary.csv", index=False)

    logger.info("=== VALIDATION SUMMARY ===")
    for _, row in summary_df.iterrows():
        logger.info(f"  {row['module']}: {row['metric']} = {row['value']:.3f} [{row['status']}]")

    return report


if __name__ == "__main__":
    run()
