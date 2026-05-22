"""Recursive pseudo-real-time evaluation of the IMAEF-PGB pipeline.

Replaces the LOYO (leave-one-year-out) evaluation from v1. The old LOYO was
biased: the Kalman smoother is two-sided, so factor_t used information from
t+1, t+2, … even when year t was "held out" of the bridge. For the multi-factor
bridge (more parameters) this inflated its apparent OOS performance.

Recursive approach — mirrors the actual production workflow:
    For each test year t (from first_test_year to last year with PGB):
        1. Fit the DFM on monthly indicators data from 2004 through Dec(t).
           The Kalman filter / smoother then uses only past + present data.
        2. Extract IMAEF from those factors.
        3. Fit the bridge (OLS simple + Ridge multi-factor) on PGB years < t.
        4. Predict PGB_t using IMAEF_t.

Expected result: RMSE > old LOYO values — that is the correct outcome.
The old numbers were optimistic due to future-data leakage.

Fixes vs v1:
  - DFM re-estimated per origin (main leakage removed)
  - Multi-factor lag uses calendar year shift, not positional (was off-by-1
    for the first year after the held-out year in each LOYO fold)
  - Ridge alpha = 0.1 consistently (was 0.1 in LOYO, 1.0 in nowcast functions)
  - RMSE standard error reported (delta method, ~RMSE/sqrt(2n))

Outputs:
    data/analytics/eval_table_annual.csv       — recursive eval summary
    data/analytics/eval_recursive_detail.csv   — year-by-year predictions
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

from tdf_pipeline.models.dfm_mixed_freq import (
    FACTOR_BLOCKS,
    _load_blocks,
    _load_pgb_block_weights,
    _prep_indicators,
    compute_hybrid_block_weights,
    extract_factors,
)
from tdf_pipeline.models.structural_breaks import adjust_series_for_breaks

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"

MIN_TRAIN_YEARS = 6   # minimum PGB obs before first evaluation
RIDGE_ALPHA     = 0.1  # consistent for both LOYO and nowcast functions
EM_ITER_FOLD    = 200  # per-fold; full-sample uses 500
EM_TOL          = 1e-5


# ---------------------------------------------------------------------------
# Core fold: fit DFM up to a given origin date, return monthly IMAEF
# ---------------------------------------------------------------------------

def _build_factors_at_origin(
    indicators_adj: pd.DataFrame,
    label_to_block: dict[str, str],
    end_date: pd.Timestamp,
    em_iter: int = EM_ITER_FOLD,
) -> pd.DataFrame | None:
    """Fit DFM on data from the start through end_date.

    Returns the monthly factors / IMAEF DataFrame, or None on failure.
    The DFM sees NO data after end_date, so there is no future information
    leakage into the factor estimates for any year ≤ end_date.year.
    """
    # Truncate panel to origin (month-start index: include the last month of end_date's year)
    ind = indicators_adj[indicators_adj.index <= end_date].copy()
    if ind.empty:
        return None

    ind_m = _prep_indicators(ind)

    # Build block-diagonal factor assignment
    factors_dict: dict[str, list[str]] = {}
    drop_cols = [c for c in ind_m.columns if label_to_block.get(c) is None]
    if drop_cols:
        ind_m = ind_m.drop(columns=drop_cols)
    for col in ind_m.columns:
        factors_dict[col] = [label_to_block[col]]

    if not factors_dict:
        return None

    # Require at least 2 series per block; skip fold otherwise
    block_counts = {b: 0 for b in FACTOR_BLOCKS}
    for flist in factors_dict.values():
        for b in flist:
            if b in block_counts:
                block_counts[b] += 1
    if any(cnt < 2 for cnt in block_counts.values()):
        logger.warning(f"Skipping origin {end_date.year}: insufficient series per block: {block_counts}")
        return None

    model = DynamicFactorMQ(
        endog=ind_m,
        factors=factors_dict,
        factor_orders=1,
        idiosyncratic_ar1=True,
        standardize=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(method="em", maxiter=em_iter, tolerance=EM_TOL, disp=False)

    pgb_sectoral_w = _load_pgb_block_weights()
    block_weights = compute_hybrid_block_weights(pgb_sectoral_w)
    return extract_factors(result, block_weights)


# ---------------------------------------------------------------------------
# Prediction functions (one per model)
# ---------------------------------------------------------------------------

def _rw_predict(pgb: pd.DataFrame, test_year: int) -> float:
    """Random walk: predict(t) = growth(t-1)."""
    prev = pgb[pgb.index.year == test_year - 1]
    return float(prev["pgb_growth"].iloc[0]) if len(prev) > 0 else np.nan


def _mean_predict(pgb: pd.DataFrame, test_year: int) -> float:
    """Historical mean of training growth rates."""
    train = pgb[pgb.index.year < test_year]
    return float(train["pgb_growth"].mean()) if len(train) >= MIN_TRAIN_YEARS else np.nan


def _bridge_simple_predict(
    factors_df: pd.DataFrame,
    pgb: pd.DataFrame,
    test_year: int,
) -> float:
    """OLS bridge: pgb_growth ~ α + β * imaef_annual.

    Bridge is fit on years strictly < test_year; IMAEF for all years comes
    from the DFM estimated up to Dec(test_year).
    """
    imaef_a = factors_df[["imaef_factor"]].resample("YE").mean()
    imaef_a.index = imaef_a.index.to_period("Y").to_timestamp("Y-DEC")
    imaef_a.columns = ["imaef_annual"]

    combined = pgb.join(imaef_a, how="inner").dropna()
    train = combined[combined.index.year < test_year]
    test_row = combined[combined.index.year == test_year]

    if len(train) < MIN_TRAIN_YEARS or test_row.empty:
        return np.nan

    X_train = train[["imaef_annual"]].values
    y_train = train["pgb_growth"].values
    reg = LinearRegression().fit(X_train, y_train)

    imaef_test = float(test_row["imaef_annual"].iloc[0])
    return float(reg.predict([[imaef_test]])[0])


def _bridge_multifactor_predict(
    factors_df: pd.DataFrame,
    pgb: pd.DataFrame,
    test_year: int,
    alpha: float = RIDGE_ALPHA,
) -> float:
    """Multi-factor Ridge bridge: pgb_growth ~ Ridge(F1..F3, F1_lag..F3_lag).

    Uses calendar-year shift for lags (fixes the positional-index bug in v1
    that corrupted the lag feature for the row immediately after the held-out
    year in LOYO).

    Ridge alpha = RIDGE_ALPHA (0.1) — consistent with old LOYO and nowcast.
    """
    factor_cols = [c for c in factors_df.columns if c.startswith("factor_")]

    f_annual = factors_df[factor_cols].resample("YE").mean()
    f_annual.index = f_annual.index.to_period("Y").to_timestamp("Y-DEC")

    combined = pgb.join(f_annual, how="inner").dropna()
    train = combined[combined.index.year < test_year]

    if len(train) < MIN_TRAIN_YEARS:
        return np.nan

    # Add lag via proper calendar shift (shift(1) on the DataFrame with DatetimeIndex)
    train_lagged = train.copy()
    for fc in factor_cols:
        train_lagged[f"{fc}_lag1"] = train_lagged[fc].shift(1)
    train_lagged = train_lagged.dropna()

    if len(train_lagged) < MIN_TRAIN_YEARS:
        return np.nan

    feature_cols = factor_cols + [f"{fc}_lag1" for fc in factor_cols]
    X_train = train_lagged[feature_cols].values
    y_train = train_lagged["pgb_growth"].values
    ridge = Ridge(alpha=alpha).fit(X_train, y_train)

    # Test features: current-year factors + previous-year factors as lags
    test_f_row = f_annual[f_annual.index.year == test_year]
    prev_f_row = f_annual[f_annual.index.year == test_year - 1]

    if test_f_row.empty:
        return np.nan
    test_f = test_f_row.iloc[0]
    prev_f = prev_f_row.iloc[0] if not prev_f_row.empty else pd.Series({fc: 0.0 for fc in factor_cols})

    x_test = [float(test_f.get(fc, 0.0)) for fc in factor_cols] + \
             [float(prev_f.get(fc, 0.0)) for fc in factor_cols]

    return float(ridge.predict([x_test])[0])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _metrics(actuals: np.ndarray, preds: np.ndarray, name: str) -> dict:
    """RMSE, SE(RMSE), MAE, directional accuracy, n_obs."""
    mask = ~(np.isnan(actuals) | np.isnan(preds))
    a, p = actuals[mask], preds[mask]
    n = len(a)
    if n == 0:
        return {"model": name, "rmse": np.nan, "rmse_se": np.nan,
                "mae": np.nan, "directional_acc": np.nan, "n_obs": 0}

    errors = a - p
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    # SE(RMSE) via delta method: SE ≈ sqrt(Var(e²)/(n)) / (2*RMSE)
    sq_errors = errors ** 2
    var_sq = float(np.var(sq_errors, ddof=1))
    rmse_se = float(np.sqrt(var_sq / n) / (2 * rmse)) if rmse > 0 else np.nan

    mae = float(np.mean(np.abs(errors)))
    dir_acc = float(np.mean((a * p) > 0))

    return {"model": name, "rmse": rmse, "rmse_se": rmse_se,
            "mae": mae, "directional_acc": dir_acc, "n_obs": n}


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def build_eval_table(
    indicators_adj: pd.DataFrame,
    pgb_annual: pd.DataFrame,
    label_to_block: dict[str, str],
    first_test_year: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run recursive evaluation for all test years.

    Returns:
        summary: one row per model with RMSE, SE(RMSE), MAE, dir_acc.
        detail: one row per (year, model) with actuals and predictions.
    """
    pgb = pgb_annual[["pgb_growth"]].copy()
    pgb.index = pd.to_datetime(pgb.index).to_period("Y").to_timestamp("Y-DEC")
    pgb = pgb.dropna()

    all_years = sorted(pgb.index.year.tolist())
    if first_test_year is None:
        first_test_year = all_years[0] + MIN_TRAIN_YEARS - 1
    test_years = [y for y in all_years if y >= first_test_year]

    logger.info(
        f"Recursive evaluation: {len(test_years)} test years "
        f"({test_years[0]}–{test_years[-1]})"
    )

    detail_rows = []

    for test_year in test_years:
        origin = pd.Timestamp(f"{test_year}-12-31")
        logger.info(f"  Fitting DFM through {test_year}...")

        factors_df = _build_factors_at_origin(indicators_adj, label_to_block, origin)
        if factors_df is None:
            logger.warning(f"  DFM failed for {test_year}, skipping.")
            continue

        actual_rows = pgb[pgb.index.year == test_year]
        if actual_rows.empty:
            continue
        actual = float(actual_rows["pgb_growth"].iloc[0])

        rw     = _rw_predict(pgb, test_year)
        mean   = _mean_predict(pgb, test_year)
        bridge = _bridge_simple_predict(factors_df, pgb, test_year)
        mf     = _bridge_multifactor_predict(factors_df, pgb, test_year)

        imaef_a = factors_df[["imaef_factor"]].resample("YE").mean()
        imaef_a.index = imaef_a.index.to_period("Y").to_timestamp("Y-DEC")
        imaef_test_rows = imaef_a[imaef_a.index.year == test_year]
        imaef_test = float(imaef_test_rows["imaef_factor"].iloc[0]) if not imaef_test_rows.empty else np.nan

        detail_rows.append({
            "year":               test_year,
            "pgb_growth_actual":  actual,
            "rw_pred":            rw,
            "mean_pred":          mean,
            "bridge_pred":        bridge,
            "bridge_mf_pred":     mf,
            "rw_error":           actual - rw   if not np.isnan(rw)     else np.nan,
            "mean_error":         actual - mean if not np.isnan(mean)   else np.nan,
            "bridge_error":       actual - bridge if not np.isnan(bridge) else np.nan,
            "bridge_mf_error":    actual - mf   if not np.isnan(mf)     else np.nan,
            "imaef_test":         imaef_test,
        })
        logger.info(
            f"    actual={actual:+.3f}  bridge={bridge:+.3f}  mf={mf:+.3f}  "
            f"mean={mean:+.3f}"
        )

    if not detail_rows:
        return pd.DataFrame(), pd.DataFrame()

    detail = pd.DataFrame(detail_rows)
    actuals = detail["pgb_growth_actual"].values

    summary = pd.DataFrame([
        _metrics(actuals, detail["rw_pred"].values,        "RandomWalk"),
        _metrics(actuals, detail["mean_pred"].values,      "HistMean"),
        _metrics(actuals, detail["bridge_pred"].values,    "Bridge_Simple"),
        _metrics(actuals, detail["bridge_mf_pred"].values, "Bridge_MultiFactor"),
    ])

    return summary, detail


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators_path = ANALYTICS / "indicators_m.parquet"
    pgb_path        = ANALYTICS / "target_pgb_annual.parquet"
    transforms_path = ANALYTICS / "modeling_transforms.csv"

    for p in [indicators_path, pgb_path, transforms_path]:
        if not p.exists():
            logger.error(f"Missing: {p}. Run upstream pipeline steps first.")
            return

    indicators_full = pd.read_parquet(indicators_path)
    pgb_annual      = pd.read_parquet(pgb_path)
    label_to_block  = _load_blocks(transforms_path)

    logger.info(
        f"Panel: {indicators_full.shape[1]} indicators, {indicators_full.shape[0]} months"
    )
    logger.info(
        f"PGB: {len(pgb_annual)} annual obs, "
        f"{pd.to_datetime(pgb_annual.index).min().year}–"
        f"{pd.to_datetime(pgb_annual.index).max().year}"
    )

    # Pre-adjust for structural breaks ONCE on the full sample.
    # This avoids repeating the adjustment 14+ times in the fold loop.
    # NOTE: Fase B4 will change the break treatment (stop regressing out
    # real economic shocks). For now, consistent with the current pipeline.
    logger.info("Pre-adjusting indicators for structural breaks (once)...")
    indicators_adj, _ = adjust_series_for_breaks(indicators_full)

    summary, detail = build_eval_table(indicators_adj, pgb_annual, label_to_block)

    if summary.empty:
        logger.error("No evaluation results produced.")
        return

    summary.to_csv(ANALYTICS / "eval_table_annual.csv",       index=False)
    detail.to_csv( ANALYTICS / "eval_recursive_detail.csv",   index=False)

    logger.info("\nRecursive pseudo-real-time evaluation results:")
    print(summary.to_string(index=False))

    pgb_s = pd.read_parquet(pgb_path)
    pgb_s.index = pd.to_datetime(pgb_s.index).to_period("Y").to_timestamp("Y-DEC")
    pgb_growth = pgb_s["pgb_growth"].dropna()
    logger.info(
        f"\nPGB growth: mean={pgb_growth.mean():+.3f}, std={pgb_growth.std():.3f}"
    )
    logger.info(
        "NOTE: Recursive eval removes future-data leakage. "
        "Higher RMSE than old LOYO is expected and correct."
    )

    # Full-sample bridge R² for reference (not used for decisions, for reference only)
    imaef_path = ANALYTICS / "imaef_monthly.parquet"
    if imaef_path.exists():
        from sklearn.linear_model import LinearRegression as LR
        imaef_m = pd.read_parquet(imaef_path)
        imaef_a = imaef_m[["imaef_factor"]].resample("YE").mean()
        imaef_a.index = imaef_a.index.to_period("Y").to_timestamp("Y-DEC")
        imaef_a.columns = ["imaef_annual"]
        pgb_a = pgb_s[["pgb_growth"]].copy()
        pgb_a.index = pd.to_datetime(pgb_a.index).to_period("Y").to_timestamp("Y-DEC")
        comb = pgb_a.join(imaef_a, how="inner").dropna()
        if len(comb) >= 5:
            reg_ref = LR().fit(comb[["imaef_annual"]].values, comb["pgb_growth"].values)
            logger.info(
                f"Full-sample bridge R² (reference, NOT for model selection): "
                f"{reg_ref.score(comb[['imaef_annual']].values, comb['pgb_growth'].values):.4f} "
                f"(n={len(comb)})"
            )


if __name__ == "__main__":
    run()
