"""Indicator quality assessment: R² of each indicator vs its assigned factor.

Measures how much of each indicator's variance is explained by its block factor.
Indicators with low R² may be adding noise rather than signal.
Threshold: R² < 0.05 flagged as "low informational content."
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


def compute_indicator_r_squared(
    factors: pd.DataFrame,
    indicators: pd.DataFrame,
    meta: pd.DataFrame,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Compute R² of each indicator regressed on its assigned factor."""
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
        if len(common_idx) < 30:
            continue
        y_aligned = y.loc[common_idx]
        x_aligned = x.loc[common_idx]

        var_x = x_aligned.var()
        if var_x == 0:
            continue
        cov_xy = x_aligned.cov(y_aligned)
        beta = cov_xy / var_x
        alpha = y_aligned.mean() - beta * x_aligned.mean()
        y_pred = alpha + beta * x_aligned
        ss_res = ((y_aligned - y_pred) ** 2).sum()
        ss_tot = ((y_aligned - y_aligned.mean()) ** 2).sum()
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        rows.append({
            "indicator": col,
            "assigned_block": block,
            "assigned_factor": factor_col,
            "r_squared": r_squared,
            "beta": beta,
            "n_obs": len(common_idx),
            "low_informational_content": r_squared < threshold,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    n_low = df["low_informational_content"].sum()
    n_total = len(df)
    logger.info(f"Indicator quality: {n_total} assessed, {n_low} flagged (R² < {threshold})")

    return df


def run() -> pd.DataFrame:
    """Run indicator quality assessment."""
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

    df = compute_indicator_r_squared(factors, indicators, meta)
    df.to_csv(ANALYTICS / "indicator_quality.csv", index=False)
    logger.info(f"Saved indicator quality to {ANALYTICS / 'indicator_quality.csv'}")

    return df


if __name__ == "__main__":
    run()
