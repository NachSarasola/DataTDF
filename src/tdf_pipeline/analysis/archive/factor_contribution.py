"""Factor contribution analysis: decomposition of IMAEF by factor over time.

Shows how much each factor contributes to the IMAEF at each point in time.
Useful for identifying which sector drives economic activity in different periods.

Output:
    data/analytics/factor_contribution.csv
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


def compute_factor_contributions(
    factors: pd.DataFrame,
    weights: dict[str, float],
) -> pd.DataFrame:
    """Compute factor contributions to IMAEF over time.

    Args:
        factors: DataFrame with factor columns.
        weights: Dict mapping block names to weights.

    Returns:
        DataFrame with factor contributions and IMAEF.
    """
    block_to_factor = {
        "demanda_interna": "factor_demanda_interna",
        "turismo": "factor_turismo",
        "industria_hidrocarburos": "factor_industria_hidrocarburos",
    }

    rows = []
    for idx in factors.index:
        row = {"date": idx}
        total_contribution = 0
        for block in BLOCK_NAMES:
            factor_col = block_to_factor[block]
            if factor_col in factors.columns:
                contribution = factors.loc[idx, factor_col] * weights.get(block, 0)
                row[f"contribution_{block}"] = contribution
                total_contribution += contribution
            else:
                row[f"contribution_{block}"] = np.nan
        row["imaef_factor"] = factors.loc[idx, "imaef_factor"] if "imaef_factor" in factors.columns else total_contribution
        row["imaef_level"] = factors.loc[idx, "imaef_level"] if "imaef_level" in factors.columns else np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    """Run factor contribution analysis."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    factors_path = ANALYTICS / "imaef_monthly.parquet"
    if not factors_path.exists():
        logger.error("imaef_monthly.parquet not found. Run DFM pipeline first.")
        return pd.DataFrame()

    factors = pd.read_parquet(factors_path)
    
    bw_path = ANALYTICS / "imaef_block_weights.csv"
    if bw_path.exists():
        bw = pd.read_csv(bw_path)
        weight_col = "hybrid_weight" if "hybrid_weight" in bw.columns else "imaef_weight"
        weights = dict(zip(bw["block"], bw[weight_col]))
    else:
        from tdf_pipeline.models.dfm_mixed_freq import EQUAL_BLOCK_WEIGHTS
        weights = EQUAL_BLOCK_WEIGHTS

    df = compute_factor_contributions(factors, weights)
    df.to_csv(ANALYTICS / "factor_contribution.csv", index=False)
    logger.info(f"Saved factor contributions to {ANALYTICS / 'factor_contribution.csv'}")

    # Summary statistics
    logger.info("Factor contribution summary:")
    for block in BLOCK_NAMES:
        col = f"contribution_{block}"
        if col in df.columns:
            logger.info(f"  {block}: mean={df[col].mean():.4f}, std={df[col].std():.4f}")

    return df


if __name__ == "__main__":
    run()
