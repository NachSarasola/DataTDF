"""Validation of factor dynamics: AR order selection and base period stability.

1. AR order selection via AIC/BIC for each factor (AR(1) through AR(4)).
   Reference: Box & Jenkins (1976), "Time Series Analysis."
2. Base period stability: compare factor statistics across alternative base periods.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"

FACTOR_COLS = ["factor_demanda_interna", "factor_turismo", "factor_industria_hidrocarburos"]


def select_ar_order(
    factors: pd.DataFrame,
    max_order: int = 4,
) -> pd.DataFrame:
    """Select optimal AR order for each factor using AIC/BIC.

    Args:
        factors: DataFrame with factor columns.
        max_order: Maximum AR order to test.

    Returns:
        DataFrame with AIC, BIC for each order and optimal selection.
    """
    rows = []
    for col in FACTOR_COLS:
        if col not in factors.columns:
            continue
        series = factors[col].dropna()
        if len(series) < max_order * 4:
            continue

        best_aic = np.inf
        best_bic = np.inf
        best_aic_order = 1
        best_bic_order = 1

        for p in range(1, max_order + 1):
            try:
                model = AutoReg(series, lags=p, trend="c")
                result = model.fit()
                aic = result.aic
                bic = result.bic

                rows.append({
                    "factor": col,
                    "ar_order": p,
                    "aic": aic,
                    "bic": bic,
                    "n_obs": int(result.nobs),
                })

                if aic < best_aic:
                    best_aic = aic
                    best_aic_order = p
                if bic < best_bic:
                    best_bic = bic
                    best_bic_order = p
            except Exception:
                continue

        # Mark optimal
        for row in rows:
            if row["factor"] == col:
                row["optimal_aic"] = row["ar_order"] == best_aic_order
                row["optimal_bic"] = row["ar_order"] == best_bic_order

    df = pd.DataFrame(rows)
    return df


def validate_base_period(
    factors: pd.DataFrame,
    base_start: str = "2004-01-01",
    base_end: str = "2010-12-31",
) -> pd.DataFrame:
    """Compare factor statistics across alternative base periods."""
    alternatives = {
        "current_2004_2010": (base_start, base_end),
        "extended_2004_2015": ("2004-01-01", "2015-12-31"),
        "recent_2010_2020": ("2010-01-01", "2020-12-31"),
    }

    rows = []
    for name, (start, end) in alternatives.items():
        mask = (factors.index >= start) & (factors.index <= end)
        subset = factors[mask]
        for col in FACTOR_COLS:
            if col not in subset.columns:
                continue
            series = subset[col].dropna()
            if len(series) < 12:
                continue
            rows.append({
                "base_period": name,
                "factor": col,
                "n_obs": len(series),
                "mean": series.mean(),
                "std": series.std(),
                "min": series.min(),
                "max": series.max(),
            })

    return pd.DataFrame(rows)


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run factor dynamics validation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    factors_path = ANALYTICS / "imaef_monthly.parquet"
    if not factors_path.exists():
        logger.error("imaef_monthly.parquet not found. Run DFM pipeline first.")
        return pd.DataFrame(), pd.DataFrame()

    factors = pd.read_parquet(factors_path)
    logger.info(f"Analyzing {len(factors)} monthly factor observations")

    # 1. AR order selection
    ar_df = select_ar_order(factors, max_order=4)
    ar_df.to_csv(ANALYTICS / "factor_ar_orders.csv", index=False)
    logger.info("AR order selection (AIC/BIC):")
    for col in FACTOR_COLS:
        factor_rows = ar_df[ar_df["factor"] == col]
        if factor_rows.empty:
            continue
        aic_rows = factor_rows[factor_rows["optimal_aic"]]
        bic_rows = factor_rows[factor_rows["optimal_bic"]]
        best_aic = int(aic_rows["ar_order"].iloc[0]) if not aic_rows.empty else 1
        best_bic = int(bic_rows["ar_order"].iloc[0]) if not bic_rows.empty else 1
        logger.info(f"  {col}: AIC->AR({best_aic}), BIC->AR({best_bic})")

    # 2. Base period stability
    base_df = validate_base_period(factors)
    base_df.to_csv(ANALYTICS / "base_period_validation.csv", index=False)
    logger.info("Base period validation saved")

    return ar_df, base_df


if __name__ == "__main__":
    run()
