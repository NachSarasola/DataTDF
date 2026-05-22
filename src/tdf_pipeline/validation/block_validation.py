"""Validation of block-diagonal factor structure via factor-indicator correlations.

For each indicator, compute correlation with all 3 extracted factors.
If the highest |correlation| is with the assigned factor -> correctly assigned.

Uses PeriodIndex alignment to handle month-end vs month-start date mismatch.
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


def validate_block_assignments(
    factors: pd.DataFrame,
    indicators: pd.DataFrame,
    meta: pd.DataFrame,
) -> pd.DataFrame:
    """Validate block assignments via factor-indicator correlations."""
    label_to_block = dict(zip(meta["label"], meta["block"]))
    block_to_factor = {
        "demanda_interna": "factor_demanda_interna",
        "turismo": "factor_turismo",
        "industria_hidrocarburos": "factor_industria_hidrocarburos",
    }

    # Align indices to monthly period for compatibility
    factors_period = factors.copy()
    factors_period.index = pd.PeriodIndex(factors.index, freq="M")
    indicators_period = indicators.copy()
    indicators_period.index = pd.PeriodIndex(indicators.index, freq="M")

    rows = []
    for col in indicators_period.columns:
        block = label_to_block.get(col)
        if block is None:
            continue
        assigned_factor = block_to_factor.get(block)
        if assigned_factor is None:
            continue

        indicator_series = indicators_period[col].dropna()
        correlations = {}
        for fc in FACTOR_COLS:
            if fc not in factors_period.columns:
                continue
            factor_series = factors_period[fc].dropna()
            common = indicator_series.index.intersection(factor_series.index)
            if len(common) >= 30:
                corr = indicator_series.loc[common].corr(factor_series.loc[common])
                correlations[fc] = corr

        if not correlations:
            continue

        max_factor = max(correlations, key=lambda k: abs(correlations[k]))
        max_corr = correlations[max_factor]
        assigned_corr = correlations.get(assigned_factor, 0)
        is_correctly_assigned = max_factor == assigned_factor

        rows.append({
            "indicator": col,
            "assigned_block": block,
            "assigned_factor": assigned_factor,
            "max_corr_factor": max_factor,
            "max_corr": max_corr,
            "assigned_corr": assigned_corr,
            "correctly_assigned": is_correctly_assigned,
            "corr_demanda_interna": correlations.get("factor_demanda_interna", np.nan),
            "corr_turismo": correlations.get("factor_turismo", np.nan),
            "corr_industria_hidrocarburos": correlations.get("factor_industria_hidrocarburos", np.nan),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    n_correct = int(df["correctly_assigned"].sum())
    n_total = len(df)
    misassignment_rate = 1 - n_correct / n_total
    misassigned = df[~df["correctly_assigned"]]["indicator"].tolist()

    logger.info(f"Block validation: {n_correct}/{n_total} correctly assigned "
                f"(misassignment rate: {misassignment_rate:.1%})")
    if misassigned:
        logger.info(f"Misassigned indicators: {misassigned}")

    return df


def run() -> pd.DataFrame:
    """Run block assignment validation."""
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

    df = validate_block_assignments(factors, indicators, meta)
    df.to_csv(ANALYTICS / "block_validation.csv", index=False)
    logger.info(f"Saved block validation to {ANALYTICS / 'block_validation.csv'}")

    return df


if __name__ == "__main__":
    run()
