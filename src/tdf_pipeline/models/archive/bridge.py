"""Bridge equation benchmark for DFM evaluation.

Relates quarterly VAB growth to the quarterly average of the 2-3 monthly
indicators with highest in-sample correlation. No screening, no AIC selection —
fixed predictors chosen once and documented.

This is the second and final benchmark (besides Random Walk).
If DFM beats both RW and Bridge, the thesis claim holds.

Reference: D'Amato, Garegnani & Blanco (2014), BCRA WP 74.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


# Fixed predictors: top 2 monthly indicators by economic relevance + correlation.
# supermerc_ventas_total: consumption proxy (highest loading on factor 0)
# gas_usuarios_industriales: industrial activity proxy
BRIDGE_PREDICTORS = ["supermerc_ventas_total", "gas_usuarios_industriales"]


def _aggregate_monthly_to_quarterly(indicators_m: pd.DataFrame) -> pd.DataFrame:
    """Average monthly indicators within each quarter."""
    # Resample monthly to quarterly (mean of the 3 months)
    ind_q = indicators_m.resample("QE").mean()
    return ind_q


def fit_bridge(
    target_q: pd.DataFrame,
    indicators_m: pd.DataFrame,
    predictors: list[str] = BRIDGE_PREDICTORS,
) -> dict:
    """Fit bridge OLS: pgb_growth ~ avg_monthly_indicators_in_quarter."""
    ind_q = _aggregate_monthly_to_quarterly(indicators_m)
    # Align on quarterly index
    y = target_q["pgb_growth"].copy()
    y.index = y.index.to_period("Q").to_timestamp("Q")

    available_preds = [p for p in predictors if p in ind_q.columns]
    if not available_preds:
        raise ValueError(f"None of the bridge predictors found: {predictors}")

    df = ind_q[available_preds].join(y, how="inner").dropna()
    if len(df) < len(available_preds) + 4:
        raise ValueError(f"Not enough observations for bridge fit: {len(df)}")

    X = sm.add_constant(df[available_preds])
    model = sm.OLS(df["pgb_growth"], X).fit()

    return {
        "predictors": available_preds,
        "params": model.params.to_dict(),
        "r2": float(model.rsquared),
        "n_obs": int(model.nobs),
        "model": model,
    }


def predict_bridge(fit_result: dict, ind_q_row: pd.Series) -> float:
    """Predict quarterly growth from a fitted bridge model."""
    params = fit_result["params"]
    pred = params.get("const", 0.0)
    for p in fit_result["predictors"]:
        if p in ind_q_row.index and not np.isnan(ind_q_row[p]):
            pred += params.get(p, 0.0) * ind_q_row[p]
    return pred
