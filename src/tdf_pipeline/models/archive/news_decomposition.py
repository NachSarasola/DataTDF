"""Nowcast news decomposition (Bańbura-Modugno 2014, equations 7-9).

When a new data release arrives, the nowcast update decomposes into contributions
from each indicator's surprise (actual - model-expected):

    Δnowcast_t = Σ_j  weight_j × news_j
    news_j = (y_j,observed − y_j,model_predicted)

v2: Uses Kalman gain structure from the DFM filter results instead of
the ad-hoc proportional split. The Kalman gain K_t determines how much
each indicator's surprise updates the latent factor state:

    F_t|t = F_t|t-1 + K_t × (y_t - Z × F_t|t-1)

The contribution of indicator j to the nowcast revision is:
    contribution_j = (loading_j × K_j) × surprise_j

This is the "news" in the Bańbura-Rünstler-Marcellino-Modugno tradition,
as implemented at the NY Fed, ECB, and major central banks.

Reference: Bańbura & Modugno (2014), "Maximum Likelihood Estimation of Factor
    Models on Datasets with Arbitrary Pattern of Missing Data", JBES.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tdf_pipeline.models.dfm_mixed_freq import fit_dfm_blocks, _load_blocks

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"


def _extract_kalman_gains(result) -> np.ndarray | None:
    """Extract the Kalman gain matrix from the last filter step.

    Returns matrix of shape (n_indicators, n_factors) or None if unavailable.
    """
    try:
        filter_results = result.filter_results
        if hasattr(filter_results, "kalman_gain"):
            kg = filter_results.kalman_gain
            if kg.ndim == 3:
                return kg[:, :, -1]
            elif kg.ndim == 2:
                return kg
        if hasattr(filter_results, "predicted_state_cov") and hasattr(filter_results, "design"):
            P = filter_results.predicted_state_cov[:, :, -1]
            Z = filter_results.design[:, :, -1]
            H = filter_results.obs_cov[:, :, -1] if hasattr(filter_results, "obs_cov") else np.eye(Z.shape[0]) * 0.01
            F_mat = Z @ P @ Z.T + H
            try:
                F_inv = np.linalg.inv(F_mat)
                return P @ Z.T @ F_inv
            except np.linalg.LinAlgError:
                return None
    except Exception:
        pass
    return None


def _extract_loadings(result, indicator_names: list[str]) -> dict[str, dict[str, float]]:
    """Extract factor loadings per indicator from fitted DFM.

    Returns {indicator_name: {factor_name: loading_value}}.
    """
    loadings: dict[str, dict[str, float]] = {}
    for name in result.param_names:
        if "loading" not in name.lower():
            continue
        try:
            after_dot = name.split(".", 1)[1]
            factor_name, var_name = after_dot.split("->", 1)
            factor_name = factor_name.strip()
            var_name = var_name.strip()
            if var_name not in loadings:
                loadings[var_name] = {}
            loadings[var_name][factor_name] = float(result.params[name])
        except (IndexError, ValueError):
            continue
    return loadings


def compute_news_kalman(
    result_old,
    result_new,
    target_quarter: pd.Period,
) -> pd.DataFrame:
    """Decompose nowcast revision using Kalman gain structure.

    For each new observation:
    1. Compute surprise = actual - old_model_prediction
    2. Get Kalman gain K and loading Λ for that indicator
    3. contribution = Σ_factors (Λ_jf × K_fj) × surprise_j
    4. Scale contributions so they sum to Δnowcast

    Returns DataFrame with columns:
        indicator, month, actual, expected, news, kalman_weight, contribution
    """
    pred_old = result_old.get_prediction()
    pred_new = result_new.get_prediction()

    q_ts = target_quarter.to_timestamp("Q") + pd.offsets.MonthEnd(0)

    def _get_nc(pred_result):
        pm = pred_result.predicted_mean
        if "pgb_growth" in pm.columns:
            if q_ts in pm.index:
                return float(pm.loc[q_ts, "pgb_growth"])
            q_mask = pm.index.month.isin([3, 6, 9, 12])
            return float(pm["pgb_growth"][q_mask].iloc[-1])
        return np.nan

    nc_old = _get_nc(pred_old)
    nc_new = _get_nc(pred_new)
    delta_nc = nc_new - nc_old

    new_endog_df = pd.DataFrame(
        result_new.model.endog,
        index=pd.PeriodIndex(result_new.states.smoothed.index, freq="M"),
        columns=result_new.model.endog_names,
    )
    old_pred_df = pred_old.predicted_mean.copy()
    old_pred_df.index = pd.PeriodIndex(old_pred_df.index, freq="M")

    old_end = result_old.states.smoothed.index[-1]
    old_end_period = pd.Period(old_end, freq="M") if not isinstance(old_end, pd.Period) else old_end
    new_months = new_endog_df.index[new_endog_df.index > old_end_period]

    indicator_cols = [c for c in result_new.model.endog_names if c != "pgb_growth"]

    kalman_gain = _extract_kalman_gains(result_new)
    loadings_map = _extract_loadings(result_new, indicator_cols)

    rows = []
    for indicator in indicator_cols:
        for month in new_months:
            if month not in new_endog_df.index:
                continue
            actual_val = new_endog_df.loc[month, indicator]
            if pd.isna(actual_val):
                continue
            expected_val = (
                old_pred_df.loc[month, indicator]
                if month in old_pred_df.index and indicator in old_pred_df.columns
                else np.nan
            )
            news_val = actual_val - expected_val if pd.notna(expected_val) else actual_val

            kalman_weight = 1.0
            if kalman_gain is not None:
                ind_idx = indicator_cols.index(indicator) if indicator in indicator_cols else -1
                if ind_idx >= 0 and ind_idx < kalman_gain.shape[0]:
                    kg_row = kalman_gain[ind_idx, :]
                    ind_loadings = loadings_map.get(indicator, {})
                    weight_sum = 0.0
                    for f_idx, (f_name, loading_val) in enumerate(ind_loadings.items()):
                        if f_idx < len(kg_row):
                            weight_sum += abs(loading_val * kg_row[f_idx])
                    if weight_sum > 0:
                        kalman_weight = weight_sum

            rows.append({
                "indicator": indicator,
                "month": str(month),
                "actual": float(actual_val),
                "expected": float(expected_val) if pd.notna(expected_val) else np.nan,
                "news": float(news_val),
                "kalman_weight": float(kalman_weight),
            })

    if not rows:
        return pd.DataFrame(columns=[
            "indicator", "month", "actual", "expected", "news",
            "kalman_weight", "contribution", "target_quarter", "delta_nowcast",
        ])

    df = pd.DataFrame(rows)

    if not np.isnan(delta_nc) and delta_nc != 0:
        weighted_news = (df["news"] * df["kalman_weight"]).sum()
        if abs(weighted_news) > 1e-10:
            df["contribution"] = (df["news"] * df["kalman_weight"] / weighted_news) * delta_nc
        else:
            df["contribution"] = df["news"] / df["news"].abs().sum() * delta_nc
    else:
        df["contribution"] = 0.0

    df["target_quarter"] = str(target_quarter)
    df["delta_nowcast"] = delta_nc

    logger.info(
        f"News decomp (Kalman): {len(df)} updates, Δnowcast={delta_nc:.4f}, "
        f"top contributor={df.loc[df['contribution'].abs().idxmax(), 'indicator'] if len(df) > 0 else 'n/a'}"
    )
    return df


def compute_news(
    result_old,
    result_new,
    target_quarter: pd.Period,
) -> pd.DataFrame:
    """Backward-compatible wrapper: uses Kalman gain method by default."""
    return compute_news_kalman(result_old, result_new, target_quarter)


def compute_news_simple(
    result_old,
    result_new,
    target_quarter: pd.Period,
) -> pd.DataFrame:
    """Fallback: proportional news split (original method, no Kalman gains).

    Kept for comparison and as fallback when Kalman gains are unavailable.
    """
    pred_old = result_old.get_prediction()
    pred_new = result_new.get_prediction()

    q_ts = target_quarter.to_timestamp("Q") + pd.offsets.MonthEnd(0)

    def _get_nc(pred_result):
        pm = pred_result.predicted_mean
        if "pgb_growth" in pm.columns:
            if q_ts in pm.index:
                return float(pm.loc[q_ts, "pgb_growth"])
            q_mask = pm.index.month.isin([3, 6, 9, 12])
            return float(pm["pgb_growth"][q_mask].iloc[-1])
        return np.nan

    nc_old = _get_nc(pred_old)
    nc_new = _get_nc(pred_new)
    delta_nc = nc_new - nc_old

    new_endog_df = pd.DataFrame(
        result_new.model.endog,
        index=pd.PeriodIndex(result_new.states.smoothed.index, freq="M"),
        columns=result_new.model.endog_names,
    )
    old_pred_df = pred_old.predicted_mean.copy()
    old_pred_df.index = pd.PeriodIndex(old_pred_df.index, freq="M")

    old_end = result_old.states.smoothed.index[-1]
    old_end_period = pd.Period(old_end, freq="M") if not isinstance(old_end, pd.Period) else old_end
    new_months = new_endog_df.index[new_endog_df.index > old_end_period]

    indicator_cols = [c for c in result_new.model.endog_names if c != "pgb_growth"]

    rows = []
    for indicator in indicator_cols:
        for month in new_months:
            if month not in new_endog_df.index:
                continue
            actual_val = new_endog_df.loc[month, indicator]
            if pd.isna(actual_val):
                continue
            expected_val = (
                old_pred_df.loc[month, indicator]
                if month in old_pred_df.index and indicator in old_pred_df.columns
                else np.nan
            )
            news_val = actual_val - expected_val if pd.notna(expected_val) else actual_val

            rows.append({
                "indicator": indicator,
                "month": str(month),
                "actual": float(actual_val),
                "expected": float(expected_val) if pd.notna(expected_val) else np.nan,
                "news": float(news_val),
            })

    if not rows:
        return pd.DataFrame(columns=["indicator", "month", "actual", "expected", "news", "contribution"])

    df = pd.DataFrame(rows)
    total_abs_news = df["news"].abs().sum()
    if total_abs_news > 0 and not np.isnan(delta_nc):
        df["weight"] = df["news"].abs() / total_abs_news
        df["contribution"] = df["weight"] * delta_nc * np.sign(df["news"])
    else:
        df["contribution"] = 0.0

    df["target_quarter"] = str(target_quarter)
    df["delta_nowcast"] = delta_nc
    return df


def run_one_vintage(
    target_a: pd.DataFrame,
    indicators_m: pd.DataFrame,
    cutoff_old: str,
    cutoff_new: str,
    target_year: str,
) -> pd.DataFrame:
    """Compute news between two data vintages for a given target year."""
    ind_old = indicators_m[indicators_m.index <= cutoff_old]
    ind_new = indicators_m[indicators_m.index <= cutoff_new]

    ty = pd.Period(target_year, "Y")

    label_to_block = _load_blocks(ANALYTICS / "modeling_transforms.csv")
    result_old, _ = fit_dfm_blocks(ind_old, label_to_block=label_to_block, factor_order=1, em_iter=500)
    result_new, _ = fit_dfm_blocks(ind_new, label_to_block=label_to_block, factor_order=1, em_iter=500)

    return compute_news_kalman(result_old, result_new, ty)


def run() -> None:
    """Compute news for the most recent month vs the previous month."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators = pd.read_parquet(ANALYTICS / "indicators_m.parquet")

    last_date = indicators.index[indicators.notna().any(axis=1)].max()
    prev_date = last_date - pd.offsets.MonthEnd(1)
    target_year = str(last_date.year)

    logger.info(f"News decomp: {prev_date.date()} → {last_date.date()}, target_year={target_year}")

    # Annual PGB target (used for labeling only; DFM is monthly-only)
    pgb_annual = pd.read_parquet(ANALYTICS / "target_pgb_annual.parquet")

    news_df = run_one_vintage(
        pgb_annual, indicators,
        cutoff_old=str(prev_date.date()),
        cutoff_new=str(last_date.date()),
        target_year=target_year,
    )

    news_df.to_parquet(ANALYTICS / "nowcast_news.parquet")
    news_df.to_csv(ANALYTICS / "nowcast_news.csv", index=False)
    logger.info(f"Saved news: {news_df.shape}")

    if len(news_df) > 0:
        top = news_df.reindex(news_df["contribution"].abs().sort_values(ascending=False).index)
        print("Top 5 contributors to nowcast revision:")
        print(top[["indicator", "news", "contribution"]].head(5).to_string(index=False))


if __name__ == "__main__":
    run()
