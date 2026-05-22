from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

logger = logging.getLogger(__name__)


def get_family(col: str) -> str:
    """Extract family prefix for a variable to identify same-sector/trivial pairs."""
    parts = col.split("_")
    if len(parts) > 1:
        first = parts[0]
        # Standard economic sectors/families in TDF dataset
        if first in [
            "supermerc", "empleo", "salario", "aereo", "hab", "plazas",
            "ind", "elec", "ganaderia", "combustibles", "frontera",
            "pernoctaciones", "viajeros", "tasa"
        ]:
            return first
    return col


def compute_lagged_correlations(
    wide_df: pd.DataFrame,
    max_lag: int = 12,
    target_series: list[str] | None = None,
    max_predictors: int = 80,
    transforms_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute statistically robust lagged correlations between indicators.

    Args:
        wide_df: DataFrame with stationary series as columns and DateIndex.
        max_lag: Maximum lag in months (positive integers, default 12).
        target_series: List of target series UIDs/labels. If None, uses all.
        max_predictors: Maximum number of predictor series.
        transforms_df: Optional transforms metadata to extract blocks.

    Returns:
        DataFrame with columns:
            - target_series_uid
            - predictor_series_uid
            - lag_periods
            - corr (coefficient)
            - p_value (statistical significance)
            - n_obs (effective overlap months)
            - relation_type ('inter_sector', 'intra_sector', 'trivial')
            - target_block
            - predictor_block
            - corr_abs (absolute correlation)
    """
    if wide_df.empty:
        return pd.DataFrame()

    cols = list(wide_df.columns)
    if target_series:
        targets = [c for c in target_series if c in cols]
    else:
        targets = cols
    
    predictors = cols[: min(max_predictors, len(cols))]

    # Build block map
    col_to_block = {}
    if transforms_df is not None and not transforms_df.empty:
        if "label" in transforms_df.columns and "block" in transforms_df.columns:
            col_to_block = dict(zip(transforms_df["label"], transforms_df["block"]))
        elif "lookup_key" in transforms_df.columns and "block" in transforms_df.columns:
            col_to_block = dict(zip(transforms_df["lookup_key"], transforms_df["block"]))

    rows: list[dict[str, float | str | int | None]] = []

    for target in targets:
        y = wide_df[target]
        target_family = get_family(target)
        target_block = col_to_block.get(target, "unknown")

        for pred in predictors:
            if pred == target:
                continue

            x = wide_df[pred]
            pred_family = get_family(pred)
            pred_block = col_to_block.get(pred, "unknown")

            # Classify relationship
            if target_family == pred_family:
                relation_type = "trivial"
            elif target_block != "unknown" and pred_block != "unknown" and target_block != pred_block:
                relation_type = "inter_sector"
            else:
                relation_type = "intra_sector"

            for lag in range(0, max_lag + 1):
                aligned = pd.concat([y, x.shift(lag)], axis=1).dropna()
                
                # Strict threshold: at least 36 months of overlap (3 full years)
                if len(aligned) < 36:
                    continue

                try:
                    corr, p_val = pearsonr(aligned.iloc[:, 0], aligned.iloc[:, 1])
                except Exception:
                    continue

                if pd.isna(corr) or pd.isna(p_val):
                    continue

                rows.append(
                    {
                        "target_series_uid": target,
                        "predictor_series_uid": pred,
                        "lag_periods": lag,
                        "corr": float(corr),
                        "p_value": float(p_val),
                        "n_obs": int(len(aligned)),
                        "relation_type": relation_type,
                        "target_block": target_block,
                        "predictor_block": pred_block,
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["corr_abs"] = df["corr"].abs()
    # Sort by absolute correlation strength
    df = df.sort_values(["target_series_uid", "corr_abs"], ascending=[True, False]).reset_index(drop=True)
    return df


