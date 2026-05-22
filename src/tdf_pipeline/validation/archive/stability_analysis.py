"""Stability analysis: rolling window factor loadings and structural change tests.

Analyzes whether factor loadings are stable over time or change during specific periods.

Tests:
1. Rolling window factor-indicator correlations (5-year window)
2. Comparison of correlations: pre-COVID vs post-COVID
3. Structural change detection

Output:
    data/analytics/stability_analysis.csv
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"

FACTOR_COLS = ["factor_demanda_interna", "factor_turismo", "factor_industria_hidrocarburos"]
BLOCK_NAMES = ["demanda_interna", "turismo", "industria_hidrocarburos"]


def compute_stability_analysis(
    factors: pd.DataFrame,
    indicators: pd.DataFrame,
    meta: pd.DataFrame,
    window_months: int = 60,
) -> pd.DataFrame:
    """Compute rolling window factor-indicator correlations.

    Args:
        factors: DataFrame with factor columns.
        indicators: Monthly indicator panel.
        meta: DataFrame with [label, block] mapping.
        window_months: Rolling window size in months.

    Returns:
        DataFrame with rolling correlations and stability metrics.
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
        if len(common_idx) < window_months + 10:
            continue

        y_aligned = y.loc[common_idx]
        x_aligned = x.loc[common_idx]

        # Rolling correlations
        rolling_corr = y_aligned.rolling(window=window_months).corr(x_aligned)
        
        # Pre-COVID (before 2020-03) vs Post-COVID (after 2020-03)
        pre_covid = y_aligned.loc[:'2020-02']
        post_covid = y_aligned.loc['2020-04':]
        x_pre = x_aligned.loc[:'2020-02']
        x_post = x_aligned.loc['2020-04':]

        corr_pre = pre_covid.corr(x_pre) if len(pre_covid) >= 30 else np.nan
        corr_post = post_covid.corr(x_post) if len(post_covid) >= 30 else np.nan
        corr_change = corr_post - corr_pre if not np.isnan(corr_pre) and not np.isnan(corr_post) else np.nan

        rows.append({
            "indicator": col,
            "block": block,
            "n_obs": len(common_idx),
            "rolling_corr_mean": rolling_corr.mean(),
            "rolling_corr_std": rolling_corr.std(),
            "rolling_corr_min": rolling_corr.min(),
            "rolling_corr_max": rolling_corr.max(),
            "corr_pre_covid": corr_pre,
            "corr_post_covid": corr_post,
            "corr_change": corr_change,
            "stable": abs(corr_change) < 0.2 if not np.isnan(corr_change) else None,
        })

    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    """Run stability analysis."""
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

    df = compute_stability_analysis(factors, indicators, meta, window_months=60)
    df.to_csv(ANALYTICS / "stability_analysis.csv", index=False)
    logger.info(f"Saved stability analysis to {ANALYTICS / 'stability_analysis.csv'}")

    # Summary
    if not df.empty:
        n_stable = df["stable"].sum()
        n_total = len(df)
        logger.info(f"Stability: {n_stable}/{n_total} indicators stable across COVID")

    return df


if __name__ == "__main__":
    run()
