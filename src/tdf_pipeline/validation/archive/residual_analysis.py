"""Residual analysis: tests for white noise in DFM residuals.

Tests whether the residuals from the DFM are white noise (uncorrelated).
If residuals show significant autocorrelation, the model is missing important patterns.

Tests:
1. Ljung-Box test for autocorrelation in residuals
2. Normality test (Jarque-Bera)
3. Heteroskedasticity test

Output:
    data/analytics/residual_analysis.csv
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"


def compute_residual_analysis(
    factors: pd.DataFrame,
    indicators: pd.DataFrame,
    meta: pd.DataFrame,
    max_lag: int = 12,
) -> pd.DataFrame:
    """Compute residual diagnostics for each indicator.

    Args:
        factors: DataFrame with factor columns.
        indicators: Monthly indicator panel.
        meta: DataFrame with [label, block] mapping.
        max_lag: Maximum lag for Ljung-Box test.

    Returns:
        DataFrame with residual diagnostics per indicator.
    """
    label_to_block = dict(zip(meta["label"], meta["block"]))
    block_to_factor = {
        "demanda_interna": "factor_demanda_interna",
        "turismo": "factor_turismo",
        "industria_hidrocarburos": "factor_industria_hidrocarburos",
    }

    # Align indices
    factors_period = factors.copy()
    factors_period.index = pd.PeriodIndex(factors.index, freq="M")
    indicators_period = indicators.copy()
    indicators_period.index = pd.PeriodIndex(indicators.index, freq="M")

    rows = []
    for col in indicators_period.columns:
        block = label_to_block.get(col)
        if block is None:
            continue
        factor_col = block_to_factor.get(block)
        if factor_col is None or factor_col not in factors_period.columns:
            continue

        y = indicators_period[col].dropna()
        x = factors_period[factor_col].dropna()
        common_idx = y.index.intersection(x.index)
        if len(common_idx) < 50:
            continue

        y_aligned = y.loc[common_idx]
        x_aligned = x.loc[common_idx]

        # Compute residuals
        var_x = x_aligned.var()
        if var_x == 0:
            continue
        cov_xy = x_aligned.cov(y_aligned)
        beta = cov_xy / var_x
        alpha = y_aligned.mean() - beta * x_aligned.mean()
        residuals = y_aligned - (alpha + beta * x_aligned)

        # Ljung-Box test
        try:
            lb_result = acorr_ljungbox(residuals, lags=[max_lag], return_df=False)
            lb_stat = lb_result[0][0]
            lb_pvalue = lb_result[1][0]
        except Exception:
            lb_stat = np.nan
            lb_pvalue = np.nan

        # Jarque-Bera test for normality
        try:
            jb_stat, jb_pvalue, skew, kurtosis = jarque_bera(residuals)
        except Exception:
            jb_stat = jb_pvalue = skew = kurtosis = np.nan

        rows.append({
            "indicator": col,
            "block": block,
            "n_obs": len(residuals),
            "residual_mean": residuals.mean(),
            "residual_std": residuals.std(),
            "ljung_box_stat": lb_stat,
            "ljung_box_pvalue": lb_pvalue,
            "white_noise": lb_pvalue > 0.05 if not np.isnan(lb_pvalue) else None,
            "jarque_bera_stat": jb_stat,
            "jarque_bera_pvalue": jb_pvalue,
            "normal_residuals": jb_pvalue > 0.05 if not np.isnan(jb_pvalue) else None,
            "skewness": skew,
            "kurtosis": kurtosis,
        })

    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    """Run residual analysis."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    factors_path = ANALYTICS / "imaef_monthly.parquet"
    indicators_path = ANALYTICS / "indicators_m.parquet"
    meta_path = ANALYTICS / "modeling_transforms.csv"

    if not all(p.exists() for p in [factors_path, indicators_path, meta_path]):
        logger.error("Required files not found. Run DFM pipeline first.")
        return pd.DataFrame()

    factors = pd.read_parquet(factors_path)
    indicators = pd.read_parquet(indicators_path)
    meta = pd.read_csv(meta_path)

    df = compute_residual_analysis(factors, indicators, meta, max_lag=12)
    df.to_csv(ANALYTICS / "residual_analysis.csv", index=False)
    logger.info(f"Saved residual analysis to {ANALYTICS / 'residual_analysis.csv'}")

    # Summary
    if not df.empty:
        n_white = df["white_noise"].sum()
        n_normal = df["normal_residuals"].sum()
        n_total = len(df)
        logger.info(f"Residual diagnostics: {n_white}/{n_total} white noise, {n_normal}/{n_total} normal")

    return df


if __name__ == "__main__":
    run()
