"""Cross-factor analysis: correlations and Granger causality between factors.

Analyzes the relationships between the three economic block factors:
1. Correlation matrix between factors
2. Lead-lag analysis (which factor leads which)
3. Granger causality tests between factors

Output:
    data/analytics/cross_factor_analysis.csv
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"

FACTOR_COLS = ["factor_demanda_interna", "factor_turismo", "factor_industria_hidrocarburos"]
BLOCK_NAMES = ["demanda_interna", "turismo", "industria_hidrocarburos"]


def compute_cross_factor_analysis(
    factors: pd.DataFrame,
    max_lag: int = 6,
) -> pd.DataFrame:
    """Compute cross-factor correlations and Granger causality.

    Args:
        factors: DataFrame with factor columns.
        max_lag: Maximum lag for Granger tests.

    Returns:
        DataFrame with cross-factor analysis results.
    """
    rows = []

    # 1. Correlation matrix
    corr_matrix = factors[FACTOR_COLS].corr()
    for i, f1 in enumerate(FACTOR_COLS):
        for j, f2 in enumerate(FACTOR_COLS):
            if i >= j:
                continue
            corr = corr_matrix.loc[f1, f2]
            rows.append({
                "analysis": "correlation",
                "factor_1": f1,
                "factor_2": f2,
                "lag": 0,
                "statistic": corr,
                "p_value": None,
            })

    # 2. Lead-lag correlations
    for i, f1 in enumerate(FACTOR_COLS):
        for j, f2 in enumerate(FACTOR_COLS):
            if i == j:
                continue
            for lag in range(1, max_lag + 1):
                f1_lagged = factors[f1].shift(lag)
                aligned = pd.concat([f1_lagged, factors[f2]], axis=1).dropna()
                if len(aligned) >= 30:
                    corr, pvalue = stats.pearsonr(aligned.iloc[:, 0], aligned.iloc[:, 1])
                    rows.append({
                        "analysis": "lead_lag",
                        "factor_1": f1,
                        "factor_2": f2,
                        "lag": lag,
                        "statistic": corr,
                        "p_value": pvalue,
                    })

    # 3. Granger causality between factors
    for i, f1 in enumerate(FACTOR_COLS):
        for j, f2 in enumerate(FACTOR_COLS):
            if i == j:
                continue
            pair = factors[[f1, f2]].dropna()
            if len(pair) < max_lag * 6:
                continue
            try:
                result = grangercausalitytests(
                    pair[[f2, f1]],  # Test if f1 Granger-causes f2
                    maxlag=max_lag,
                    verbose=False,
                )
                for lag in range(1, max_lag + 1):
                    if lag not in result:
                        continue
                    test_results = result[lag][0]
                    f_stat = test_results["ssr_ftest"][0]
                    p_value = test_results["ssr_ftest"][1]
                    rows.append({
                        "analysis": "granger",
                        "factor_1": f1,
                        "factor_2": f2,
                        "lag": lag,
                        "statistic": f_stat,
                        "p_value": p_value,
                    })
            except Exception:
                continue

    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    """Run cross-factor analysis."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    factors_path = ANALYTICS / "imaef_monthly.parquet"
    if not factors_path.exists():
        logger.error("imaef_monthly.parquet not found. Run DFM pipeline first.")
        return pd.DataFrame()

    factors = pd.read_parquet(factors_path)
    logger.info(f"Analyzing cross-factor relationships for {len(factors)} months")

    df = compute_cross_factor_analysis(factors, max_lag=6)
    df.to_csv(ANALYTICS / "cross_factor_analysis.csv", index=False)
    logger.info(f"Saved cross-factor analysis to {ANALYTICS / 'cross_factor_analysis.csv'}")

    # Summary
    corr_rows = df[df["analysis"] == "correlation"]
    logger.info("Factor correlations:")
    for _, row in corr_rows.iterrows():
        logger.info(f"  {row['factor_1']} <-> {row['factor_2']}: r={row['statistic']:.4f}")

    granger_rows = df[df["analysis"] == "granger"]
    if not granger_rows.empty:
        significant = granger_rows[granger_rows["p_value"] < 0.05]
        logger.info(f"Significant Granger causality: {len(significant)} relationships")

    return df


if __name__ == "__main__":
    run()
