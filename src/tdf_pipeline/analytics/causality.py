from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests


def run_granger_scan(
    wide_df: pd.DataFrame,
    target_series: list[str] | None = None,
    max_predictors: int = 40,
    max_lag: int = 6,
) -> pd.DataFrame:
    if wide_df.empty:
        return pd.DataFrame()
    cols = list(wide_df.columns)
    targets = [c for c in (target_series or cols[:5]) if c in cols]
    predictors = cols[: min(max_predictors, len(cols))]
    rows: list[dict[str, float | str | int]] = []

    for target in targets:
        for pred in predictors:
            if pred == target:
                continue
            pair = wide_df[[target, pred]].dropna()
            if len(pair) < max(30, max_lag * 6):
                continue
            try:
                result = grangercausalitytests(pair[[target, pred]], maxlag=max_lag, verbose=False)
                for lag in range(1, max_lag + 1):
                    p_value = float(result[lag][0]["ssr_ftest"][1])
                    rows.append(
                        {
                            "target_series_uid": target,
                            "predictor_series_uid": pred,
                            "lag": lag,
                            "granger_pvalue": p_value,
                        }
                    )
            except Exception:
                continue
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    best = (
        out.groupby(["target_series_uid", "predictor_series_uid"], dropna=False)["granger_pvalue"]
        .min()
        .reset_index(name="best_pvalue")
    )
    return best.sort_values("best_pvalue", ascending=True).reset_index(drop=True)


def run_var_irf(
    wide_df: pd.DataFrame,
    selected_series: list[str],
    max_lags: int = 6,
    irf_horizon: int = 8,
) -> tuple[pd.DataFrame, dict[str, float]]:
    series = [c for c in selected_series if c in wide_df.columns]
    if len(series) < 2:
        return pd.DataFrame(), {}
    data = wide_df[series].dropna()
    if len(data) < max(30, max_lags * 8):
        return pd.DataFrame(), {}

    model = VAR(data)
    fit = model.fit(maxlags=max_lags, ic="aic")
    irf = fit.irf(irf_horizon)
    rows: list[dict[str, float | str | int]] = []
    for i, impulse in enumerate(series):
        for j, response in enumerate(series):
            for h in range(irf_horizon + 1):
                rows.append(
                    {
                        "impulse_series_uid": impulse,
                        "response_series_uid": response,
                        "horizon": h,
                        "irf_value": float(irf.irfs[h, j, i]),
                    }
                )
    diag = {
        "n_obs": float(len(data)),
        "k_ar": float(fit.k_ar),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
    }
    return pd.DataFrame(rows), diag


def run_local_projections(
    wide_df: pd.DataFrame,
    target_series_uid: str,
    impulse_series_uid: str,
    horizons: int = 6,
    lags: int = 2,
) -> pd.DataFrame:
    if target_series_uid not in wide_df.columns or impulse_series_uid not in wide_df.columns:
        return pd.DataFrame()
    df = wide_df[[target_series_uid, impulse_series_uid]].dropna().copy()
    if len(df) < 40:
        return pd.DataFrame()

    rows: list[dict[str, float | int | str]] = []
    y = df[target_series_uid]
    x = df[impulse_series_uid]
    for h in range(horizons + 1):
        y_h = y.shift(-h)
        reg = pd.DataFrame({"y_h": y_h, "shock": x})
        for lag in range(1, lags + 1):
            reg[f"y_lag_{lag}"] = y.shift(lag)
            reg[f"x_lag_{lag}"] = x.shift(lag)
        reg = reg.dropna()
        if len(reg) < 25:
            continue
        X = sm.add_constant(reg.drop(columns=["y_h"]))
        model = sm.OLS(reg["y_h"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
        coef = float(model.params.get("shock", np.nan))
        se = float(model.bse.get("shock", np.nan))
        rows.append(
            {
                "target_series_uid": target_series_uid,
                "impulse_series_uid": impulse_series_uid,
                "horizon": h,
                "lp_beta": coef,
                "lp_se": se,
                "lp_t": coef / se if se != 0 and not np.isnan(se) else np.nan,
                "n_obs": int(len(reg)),
            }
        )
    return pd.DataFrame(rows)

