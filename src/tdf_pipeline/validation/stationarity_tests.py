"""Augmented Dickey-Fuller tests for stationarity of transformed indicators.

Reference: Dickey, D.A. & Fuller, W.A. (1979). "Distribution of the Estimators
for Autoregressive Time Series with a Unit Root." Journal of the American
Statistical Association, 74(366), 427-431.

Tests H0: series has a unit root (non-stationary)
Reject H0 at p < 0.05 → series is stationary.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"


def run_adf_tests(
    indicators: pd.DataFrame,
    significance: float = 0.05,
) -> pd.DataFrame:
    """Run ADF tests on all indicator series.

    Args:
        indicators: Monthly indicator panel (transformed).
        significance: Significance level for rejection.

    Returns:
        DataFrame with ADF statistic, p-value, and stationarity decision.
    """
    rows = []
    for col in indicators.columns:
        series = indicators[col].dropna()
        if len(series) < 20:
            logger.warning(f"Skipping {col}: only {len(series)} observations")
            continue
        try:
            result = adfuller(series, autolag="AIC")
            rows.append({
                "series": col,
                "adf_statistic": result[0],
                "p_value": result[1],
                "n_lags": result[2],
                "n_obs": result[3],
                "stationary": result[1] < significance,
            })
        except Exception as e:
            logger.warning(f"ADF test failed for {col}: {e}")
            rows.append({
                "series": col,
                "adf_statistic": None,
                "p_value": None,
                "n_lags": None,
                "n_obs": len(series),
                "stationary": None,
            })

    df = pd.DataFrame(rows)
    n_stationary = df["stationary"].sum()
    n_total = df["stationary"].notna().sum()
    logger.info(f"ADF tests: {n_stationary}/{n_total} series stationary at {significance} level")
    return df


def run() -> pd.DataFrame:
    """Run stationarity analysis."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators_path = ANALYTICS / "indicators_m.parquet"
    if not indicators_path.exists():
        logger.error("indicators_m.parquet not found. Run build_modeling_dataset first.")
        return pd.DataFrame()

    indicators = pd.read_parquet(indicators_path)
    logger.info(f"Testing {indicators.shape[1]} series for stationarity")

    df = run_adf_tests(indicators)
    df.to_csv(ANALYTICS / "stationarity_tests.csv", index=False)
    logger.info(f"Saved stationarity results to {ANALYTICS / 'stationarity_tests.csv'}")

    return df


if __name__ == "__main__":
    run()
