"""Validation and comparison of IMAEF block weights from five sources.

Primary source: hybrid (IIBB turismo 8% + PGB sectorial industria/demanda).
Diagnostic sources: PGB sectorial (13_1_11), IIBB shares, empirical (|corr|),
and non-circular Ridge.

Outputs:
    data/analytics/weight_validation.csv
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tdf_pipeline.models.dfm_mixed_freq import (
    FACTOR_BLOCKS,
    IIBB_BLOCK_WEIGHTS,
    compute_hybrid_block_weights,
    compute_ridge_block_weights,
    EQUAL_BLOCK_WEIGHTS,
)
from tdf_pipeline.processing.build_modeling_dataset import INDICATOR_CATALOG
from tdf_pipeline.processing.extract_pgb_sectoral import (
    extract_sectoral_shares,
    compute_block_weights,
)

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"


def _label_to_block() -> dict[str, str]:
    return {label: block for _, _, label, block, _, _ in INDICATOR_CATALOG}


def _load_empirical_weights() -> dict[str, float]:
    """Load empirical (correlation) weights from imaef_block_weights.csv."""
    path = ANALYTICS / "imaef_block_weights.csv"
    if not path.exists():
        return dict(EQUAL_BLOCK_WEIGHTS)
    df = pd.read_csv(path)
    if "empirical_weight" not in df.columns:
        return dict(EQUAL_BLOCK_WEIGHTS)
    return dict(zip(df["block"], df["empirical_weight"]))


def run() -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators_path = ANALYTICS / "indicators_m.parquet"
    target_path = ANALYTICS / "target_vabk_q.parquet"
    if not indicators_path.exists():
        logger.error("indicators_m.parquet not found. Run build_modeling_dataset first.")
        return pd.DataFrame()

    # --- 1. PGB sectorial weights (base for hybrid) ---
    try:
        shares = extract_sectoral_shares()
        pgb_weights = compute_block_weights(shares)
    except Exception as e:
        logger.warning(f"PGB sectorial weights failed: {e}")
        pgb_weights = dict(EQUAL_BLOCK_WEIGHTS)

    # --- 2. Hybrid weights (PRIMARY for IMAEF v5) ---
    hybrid_weights = compute_hybrid_block_weights(pgb_weights)
    logger.info("Hybrid weights (PRIMARY, IIBB turismo + PGB sectorial):")
    for blk, w in sorted(hybrid_weights.items(), key=lambda x: -x[1]):
        logger.info(f"  {blk:<28s}  {w:.4f}  ({w*100:.1f}%)")

    # --- 3. Empirical (correlation) weights (diagnostic) ---
    empirical_weights = _load_empirical_weights()
    logger.info("Empirical weights (diagnostic, |corr| with annual PGB):")
    for blk, w in sorted(empirical_weights.items(), key=lambda x: -x[1]):
        logger.info(f"  {blk:<28s}  {w:.4f}  ({w*100:.1f}%)")

    # --- 4. Ridge weights (diagnostic) ---
    ridge_weights: dict[str, float] = dict(EQUAL_BLOCK_WEIGHTS)
    ridge_diag: dict = {"r_squared": np.nan, "n_obs": 0}
    if indicators_path.exists() and target_path.exists():
        indicators = pd.read_parquet(indicators_path)
        target_q = pd.read_parquet(target_path)
        label_to_block = _label_to_block()
        try:
            ridge_weights, ridge_diag = compute_ridge_block_weights(
                indicators, target_q, label_to_block
            )
        except Exception as e:
            logger.warning(f"Ridge weights failed: {e}")

    # --- 5. Comparison table ---
    rows = []
    for block in FACTOR_BLOCKS:
        h_w = hybrid_weights.get(block, np.nan)
        p_w = pgb_weights.get(block, np.nan)
        e_w = empirical_weights.get(block, np.nan)
        i_w = IIBB_BLOCK_WEIGHTS.get(block, np.nan)
        r_w = ridge_weights.get(block, np.nan)
        rows.append({
            "block": block,
            "hybrid_weight":        h_w,
            "pgb_sectoral_weight":  p_w,
            "iibb_weight":          i_w,
            "empirical_weight":     e_w,
            "ridge_weight":         r_w,
            "hybrid_vs_pgb_pp":  (h_w - p_w) * 100 if pd.notna(h_w) else np.nan,
            "hybrid_vs_iibb_pp": (h_w - i_w) * 100 if pd.notna(h_w) else np.nan,
        })
    df = pd.DataFrame(rows)
    df.attrs["ridge_r_squared"] = ridge_diag.get("r_squared", np.nan)
    df.attrs["n_obs"] = ridge_diag.get("n_obs", 0)

    df.to_csv(ANALYTICS / "weight_validation.csv", index=False)
    logger.info("Weight comparison (hybrid = primary for IMAEF v5):")
    for _, row in df.iterrows():
        logger.info(
            f"  {row['block']}: hybrid={row['hybrid_weight']:.3f}, "
            f"PGB_sect={row['pgb_sectoral_weight']:.3f} ({row['hybrid_vs_pgb_pp']:+.1f}pp), "
            f"IIBB={row['iibb_weight']:.3f} ({row['hybrid_vs_iibb_pp']:+.1f}pp), "
            f"emp={row['empirical_weight']:.3f}, ridge={row['ridge_weight']:.3f}"
        )
    return df


if __name__ == "__main__":
    run()
