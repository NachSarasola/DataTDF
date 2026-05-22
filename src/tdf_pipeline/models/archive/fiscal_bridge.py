"""Bridge equations with fiscal covariates (public spending).

Extends the baseline bridge models by incorporating provincial public
spending as an explicit predictor. This addresses the structural blind
spot of the DFM: it captures private-sector monthly activity but is
blind to fiscal shocks (e.g. 2024 Milei adjustment in TdF).

Models:
    1. Simple + fiscal: pgb ~ IMAEF + gasto_real_growth  (3 params)
    2. MF + fiscal: pgb ~ F1,F2,F3,F1_lag,F2_lag,F3_lag,gasto  (8 params, Ridge)

References:
    Ilzetzki et al. (2013) "How Big Are Fiscal Multipliers?"
    Blanchard & Leigh (2013) "Growth Forecast Errors and Fiscal Multipliers"
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LinearRegression

logger = logging.getLogger(__name__)

ROOT_DIR  = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"
STAGED    = ROOT_DIR / "data" / "staged"


def load_gasto_series() -> pd.DataFrame:
    """Load public spending series from staged data.

    Returns DataFrame with annual index and columns:
        gasto_total, gasto_personal, gasto_corriente, gasto_capital
    All in nominal pesos (need deflation).
    """
    df = pd.read_parquet(STAGED / "ipiec_targeted_series.parquet")
    gasto_names = ["gasto_publico_total", "gasto_personal",
                   "gasto_corriente", "gasto_capital"]
    sub = df[df["series_name"].isin(gasto_names)]

    result = {}
    for name in gasto_names:
        s = sub[sub["series_name"] == name][["date", "value"]].copy()
        if s.empty:
            continue
        s = s.drop_duplicates("date").set_index("date")["value"]
        s.index = pd.to_datetime(s.index)
        s.index = s.index.to_period("Y").to_timestamp("Y-DEC")
        result[name] = s

    out = pd.DataFrame(result)
    logger.info(f"Loaded gasto series: {list(out.columns)}, {len(out)} annual obs")
    return out


def deflate_gasto(gasto_df: pd.DataFrame, ipc: pd.Series) -> pd.DataFrame:
    """Deflate nominal gasto by IPC to get real spending.

    IPC is monthly; we use December value for each year.
    """
    ipc_dec = ipc[ipc.index.month == 12].copy()
    ipc_dec.index = ipc_dec.index.to_period("Y").to_timestamp("Y-DEC")

    real = gasto_df.copy()
    for col in real.columns:
        ipc_aligned = ipc_dec.reindex(real.index, method="ffill")
        valid = real[col].notna() & ipc_aligned.notna()
        real.loc[valid, col] = real.loc[valid, col] / ipc_aligned[valid] * 100

    real.columns = [c + "_real" for c in real.columns]
    return real


def compute_gasto_growth(real_gasto: pd.DataFrame) -> pd.DataFrame:
    """Compute log-diff of real spending series.

    Also creates fiscal indicators that do NOT require deflation:
    - fiscal_stance: corriente_growth - capital_growth (composition shift)
    - gasto_corrientes_share: corriente / (corriente + capital) (structural)

    The composition indicators avoid the IPC deflation problem: the IPC
    Patagonia overstates TdF inflation for government spending, making
    real gasto appear to rise in 2024 when it actually fell in purchasing
    power. Using nominal composition sidesteps this.
    """
    growth = np.log(real_gasto).diff()
    growth.columns = [c.replace("_real", "_real_growth") for c in real_gasto.columns]

    # Fiscal stance: corriente vs capital divergence
    col_corr = "gasto_corriente_real_growth"
    col_cap = "gasto_capital_real_growth"
    if col_corr in growth.columns and col_cap in growth.columns:
        growth["fiscal_stance"] = growth[col_corr] - growth[col_cap]

    # Nominal composition: corriente share of total (no deflation needed)
    col_corr_nom = "gasto_corriente"
    col_cap_nom = "gasto_capital"
    if col_corr_nom in real_gasto.columns and col_cap_nom in real_gasto.columns:
        total = real_gasto[col_corr_nom] + real_gasto[col_cap_nom]
        growth["gasto_corriente_share"] = real_gasto[col_corr_nom] / total

    return growth


def fit_bridge_simple_fiscal(
    pgb_annual: pd.DataFrame,
    imaef_annual: pd.DataFrame,
    gasto_growth: pd.DataFrame,
    gasto_col: str = "gasto_publico_total_real_growth",
) -> tuple[LinearRegression, dict]:
    """Bridge: pgb_growth ~ alpha + beta1*imaef + beta2*gasto_growth.

    3 parameters, requires ~30 obs for comfort but works with 11+
    given Ridge-like regularization from the spending signal.
    """
    pgb = pgb_annual[["pgb_growth"]].dropna().copy()
    pgb.index = pd.to_datetime(pgb.index)
    pgb.index = pgb.index.to_period("Y").to_timestamp("Y-DEC")

    imaef = imaef_annual[["imaef_annual"]].copy()
    gasto = gasto_growth[[gasto_col]].dropna()

    combined = pgb.join(imaef, how="inner").join(gasto, how="inner").dropna()

    if len(combined) < 6:
        logger.warning(f"Bridge+fiscal: only {len(combined)} obs for regression.")
        return None, {"r_squared": np.nan, "n_obs": len(combined)}

    X = combined[["imaef_annual", gasto_col]].values
    y = combined["pgb_growth"].values

    reg = LinearRegression().fit(X, y)
    r2 = float(reg.score(X, y))
    resid_std = float(np.std(y - reg.predict(X)))

    diag = {
        "r_squared": r2,
        "n_obs": len(combined),
        "intercept": float(reg.intercept_),
        "beta_imaef": float(reg.coef_[0]),
        "beta_gasto": float(reg.coef_[1]),
        "residual_std": resid_std,
    }
    logger.info(
        f"Bridge+fiscal (simple): R²={r2:.4f}, n={len(combined)}, "
        f"β_imaef={diag['beta_imaef']:+.4f}, β_gasto={diag['beta_gasto']:+.4f}, "
        f"σε={resid_std:.4f}"
    )
    return reg, diag


def fit_bridge_simple_fiscal_emae(
    pgb_annual: pd.DataFrame,
    imaef_annual: pd.DataFrame,
    gasto_growth: pd.DataFrame,
    emae_growth: pd.Series,
    gasto_col: str = "gasto_publico_total_real_growth",
) -> tuple[LinearRegression, dict]:
    """Bridge: pgb_growth ~ alpha + beta1*imaef + beta2*gasto_growth + beta3*emae_growth.

    4 parameters. EMAE national is an exogenous control that separates the
    national economic cycle from the provincial fiscal effect.

    Rationale: TDF is 48% manufacturing (electronics, plastics, textiles) selling
    to the national market. When national activity (EMAE) grows, demand for
    TDF products grows. Without this control, beta_gasto may capture national
    spillover rather than genuine fiscal effect.

    Exogeneity: TDF is ~1% of national GDP, so EMAE is exogenous to TDF.
    """
    pgb = pgb_annual[["pgb_growth"]].dropna().copy()
    pgb.index = pd.to_datetime(pgb.index)
    pgb.index = pgb.index.to_period("Y").to_timestamp("Y-DEC")

    imaef = imaef_annual[["imaef_annual"]].copy()
    gasto = gasto_growth[[gasto_col]].dropna()
    emae = emae_growth.dropna()

    combined = pgb.join(imaef, how="inner").join(gasto, how="inner").join(emae.rename("emae_growth"), how="inner").dropna()

    if len(combined) < 6:
        logger.warning(f"Bridge+fiscal+emae: only {len(combined)} obs for regression.")
        return None, {"r_squared": np.nan, "n_obs": len(combined)}

    X = combined[["imaef_annual", gasto_col, "emae_growth"]].values
    y = combined["pgb_growth"].values

    reg = LinearRegression().fit(X, y)
    r2 = float(reg.score(X, y))
    resid_std = float(np.std(y - reg.predict(X)))

    diag = {
        "r_squared": r2,
        "n_obs": len(combined),
        "intercept": float(reg.intercept_),
        "beta_imaef": float(reg.coef_[0]),
        "beta_gasto": float(reg.coef_[1]),
        "beta_emae": float(reg.coef_[2]),
        "residual_std": resid_std,
    }
    logger.info(
        f"Bridge+fiscal+emae (simple): R²={r2:.4f}, n={len(combined)}, "
        f"β_imaef={diag['beta_imaef']:+.4f}, β_gasto={diag['beta_gasto']:+.4f}, "
        f"β_emae={diag['beta_emae']:+.4f}, σε={resid_std:.4f}"
    )
    return reg, diag


def fit_bridge_mf_fiscal(
    pgb_annual: pd.DataFrame,
    factors_df: pd.DataFrame,
    gasto_growth: pd.DataFrame,
    gasto_col: str = "gasto_publico_total_real_growth",
    alpha: float = 0.1,
) -> tuple[Ridge, dict]:
    """Multi-factor Ridge bridge + fiscal:
    pgb_growth ~ Ridge(F1, F2, F3, F1_lag, F2_lag, F3_lag, gasto_growth).

    8 parameters with Ridge regularization.
    """
    factor_cols = [c for c in factors_df.columns if c.startswith("factor_")]
    f_annual = factors_df[factor_cols].resample("YE").mean()
    f_annual.index = f_annual.index.to_period("Y").to_timestamp("Y-DEC")

    pgb = pgb_annual[["pgb_growth"]].copy()
    pgb.index = pd.to_datetime(pgb.index)
    pgb.index = pgb.index.to_period("Y").to_timestamp("Y-DEC")

    gasto = gasto_growth[[gasto_col]].dropna()

    combined = pgb.join(f_annual, how="inner").join(gasto, how="inner").dropna()

    if len(combined) < 8:
        logger.warning(f"Bridge+MF+fiscal: only {len(combined)} obs.")
        return None, {"r_squared": np.nan, "n_obs": len(combined)}

    # Add lags
    for c in factor_cols:
        combined[f"{c}_lag1"] = combined[c].shift(1)
    combined = combined.dropna()

    feature_names = [c.replace("factor_", "") for c in factor_cols]
    feature_names += [c.replace("factor_", "") + "_lag1" for c in factor_cols]
    feature_names.append("gasto")

    X_cols = factor_cols + [f"{c}_lag1" for c in factor_cols] + [gasto_col]
    X = combined[X_cols].values
    y = combined["pgb_growth"].values

    ridge = Ridge(alpha=alpha).fit(X, y)
    r2 = float(ridge.score(X, y))
    resid_std = float(np.std(y - ridge.predict(X)))

    coefs = {name: float(c) for name, c in zip(feature_names, ridge.coef_)}

    XtX = X.T @ X
    ridge_inv = np.linalg.inv(XtX + alpha * np.eye(X.shape[1]))

    diag = {
        "r_squared": r2,
        "n_obs": len(combined),
        "alpha": alpha,
        "residual_std": resid_std,
        "features": feature_names,
        "coefficients": coefs,
        "intercept": float(ridge.intercept_),
        "_ridge_inv": ridge_inv,
        "_n_features": X.shape[1],
    }
    logger.info(
        f"Bridge+MF+fiscal (Ridge α={alpha}): R²={r2:.4f}, n={len(combined)}"
    )
    for name, coef in sorted(coefs.items(), key=lambda x: -abs(x[1])):
        logger.info(f"  {name:<30s}  β={coef:+.4f}")
    return ridge, diag


def nowcast_pgb_simple_fiscal(
    reg: LinearRegression,
    imaef_monthly: pd.DataFrame,
    gasto_growth: pd.DataFrame,
    current_year: int,
    gasto_col: str = "gasto_publico_total_real_growth",
    bridge_diag: dict | None = None,
) -> dict:
    """Nowcast PGB using simple bridge + fiscal covariate."""
    from scipy.stats import t as scipy_t

    if reg is None:
        return {"year": current_year, "nowcast": np.nan,
                "ci_low": np.nan, "ci_high": np.nan}

    imaef = imaef_monthly[["imaef_factor"]].copy()
    imaef.index = pd.to_datetime(imaef.index)
    year_data = imaef[imaef.index.year == current_year].dropna()

    if year_data.empty:
        return {"year": current_year, "nowcast": np.nan,
                "ci_low": np.nan, "ci_high": np.nan}

    imaef_partial = float(year_data["imaef_factor"].mean())

    # Gasto growth for current year: use latest available
    # Since gasto is annual, we use the most recent year's growth as proxy
    gasto_val = 0.0
    if gasto_col in gasto_growth.columns:
        gg = gasto_growth[gasto_col].dropna()
        if not gg.empty:
            gasto_val = float(gg.iloc[-1])

    x_nowcast = np.array([[imaef_partial, gasto_val]])
    nowcast = float(reg.predict(x_nowcast)[0])
    n_months = len(year_data)

    # CI
    n_train = bridge_diag.get("n_obs", 11) if bridge_diag else 11
    resid_std = bridge_diag.get("residual_std", 0.10) if bridge_diag else 0.10

    se_nowcast = resid_std * np.sqrt(1.0 + 1.0 / n_train)
    df = max(n_train - 3, 1)
    t_crit = scipy_t.ppf(0.95, df=df)
    ci_low = nowcast - t_crit * se_nowcast
    ci_high = nowcast + t_crit * se_nowcast

    return {
        "year": current_year,
        "months_observed": n_months,
        "nowcast": nowcast,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "imaef_partial": imaef_partial,
        "gasto_growth_used": gasto_val,
    }


def evaluate_fiscal_bridge_recursive(
    pgb_annual: pd.DataFrame,
    imaef_monthly: pd.DataFrame,
    factors_df: pd.DataFrame,
    gasto_growth: pd.DataFrame,
    gasto_col: str = "gasto_publico_total_real_growth",
    start_year: int = 2010,
) -> pd.DataFrame:
    """Recursive evaluation: re-estimate bridge+fiscal each year, predict next.

    Returns DataFrame with actual, simple_fiscal_pred, mf_fiscal_pred, errors.
    """
    pgb = pgb_annual[["pgb_growth"]].copy()
    pgb.index = pd.to_datetime(pgb.index)
    pgb.index = pgb.index.to_period("Y").to_timestamp("Y-DEC")

    imaef_a = imaef_monthly[["imaef_factor"]].resample("YE").mean()
    imaef_a.index = imaef_a.index.to_period("Y").to_timestamp("Y-DEC")
    imaef_a.columns = ["imaef_annual"]

    # Aggregate factors to annual
    factor_cols = [c for c in factors_df.columns if c.startswith("factor_")]
    f_annual = factors_df[factor_cols].resample("YE").mean()
    f_annual.index = f_annual.index.to_period("Y").to_timestamp("Y-DEC")

    # Align all to common annual index
    common_idx = pgb.index.intersection(imaef_a.index)
    pgb = pgb.loc[common_idx]
    imaef_a = imaef_a.loc[common_idx]
    f_annual = f_annual.loc[f_annual.index.isin(common_idx)]

    years = sorted(pgb.index.year.unique())
    years = [y for y in years if y >= start_year]

    rows = []
    for i, year in enumerate(years):
        # Training: all data up to year-1
        train_mask = pgb.index.year < year
        if train_mask.sum() < 6:
            continue

        pgb_train = pgb[train_mask]
        imaef_train = imaef_a[train_mask]
        f_train = f_annual[f_annual.index.year < year]
        gasto_train = gasto_growth[gasto_growth.index.year < year]

        # Simple + fiscal
        reg_s, _ = fit_bridge_simple_fiscal(
            pgb_train, imaef_train, gasto_train, gasto_col=gasto_col)

        # MF + fiscal
        reg_mf, _ = fit_bridge_mf_fiscal(
            pgb_train, f_train, gasto_train, gasto_col=gasto_col)

        # Predict
        actual = float(pgb.loc[pgb.index.year == year, "pgb_growth"].iloc[0]) \
            if (pgb.index.year == year).any() else np.nan

        # Simple fiscal prediction
        imaef_val = float(imaef_a.loc[imaef_a.index.year == year, "imaef_annual"].iloc[0]) \
            if (imaef_a.index.year == year).any() else 0.0
        gasto_val = float(gasto_growth.loc[gasto_growth.index.year == year, gasto_col].iloc[0]) \
            if (gasto_growth.index.year == year).any() and gasto_col in gasto_growth.columns else 0.0

        pred_s = float(reg_s.predict([[imaef_val, gasto_val]])[0]) if reg_s is not None else np.nan
        pred_mf = _predict_mf_fiscal(reg_mf, f_annual, year, gasto_val)

        rows.append({
            "year": year,
            "pgb_growth_actual": actual,
            "simple_fiscal_pred": pred_s,
            "mf_fiscal_pred": pred_mf,
            "simple_fiscal_error": actual - pred_s if not np.isnan(pred_s) else np.nan,
            "mf_fiscal_error": actual - pred_mf if not np.isnan(pred_mf) else np.nan,
            "imaef_annual": imaef_val,
        })

    return pd.DataFrame(rows)


def _predict_mf_fiscal(reg, f_annual, year, gasto_val):
    """Helper: predict from MF+fiscal model."""
    if reg is None:
        return np.nan
    factor_cols = [c for c in f_annual.columns if c.startswith("factor_")]
    year_factors = f_annual[f_annual.index.year == year]
    if year_factors.empty:
        return np.nan

    f_vals = [float(year_factors[c].iloc[0]) for c in factor_cols]

    # Lags: previous year
    prev_factors = f_annual[f_annual.index.year == year - 1]
    if prev_factors.empty:
        lag_vals = [0.0] * len(factor_cols)
    else:
        lag_vals = [float(prev_factors[c].iloc[0]) for c in factor_cols]

    x = np.array([f_vals + lag_vals + [gasto_val]])
    return float(reg.predict(x)[0])


MANUAL = ROOT_DIR / "data" / "manual"


def load_emae_annual() -> pd.Series:
    """Load annualized EMAE national from datos.gob.ar.

    Source: https://www.datos.gob.ar/dataset/sspm-estimador-mensual-actividad-economica-emae-base-2004/archivo/sspm_143.1
    Base 2004=100. Annual values (average of 12 months).

    Returns Series indexed by December of each year, with log-diff growth.
    """
    path = MANUAL / "emae_anual.csv"
    if not path.exists():
        logger.warning("EMAE annual not found. External control will NOT be available.")
        return None
    df = pd.read_csv(path, comment="#")
    if df.empty or "emae_original" not in df.columns:
        return None
    df = df.dropna(subset=["date", "emae_original"])
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")["emae_original"].sort_index()
    s.index = s.index.to_period("Y").to_timestamp("Y-DEC")
    return s


def _load_spliced_deflator() -> pd.Series:
    """Load spliced annual deflator (Construction 2004-2022 + IPC 2023-2026)."""
    spliced_path = ANALYTICS / "deflator_spliced.parquet"
    if not spliced_path.exists():
        raise FileNotFoundError(
            f"deflator_spliced.parquet not found. Run deflator_splice.py first."
        )
    df = pd.read_parquet(spliced_path)
    s = df.set_index("date")["deflator_spliced"]
    s.index = pd.to_datetime(s.index)
    return s


def _deflate_gasto_annual(gasto_nominal: pd.DataFrame, deflator: pd.Series) -> pd.DataFrame:
    """Deflate nominal gasto by an annual deflator series."""
    defl_clean = deflator[~deflator.index.duplicated(keep="last")]
    defl_annual = defl_clean.copy()
    defl_annual.index = defl_annual.index.to_period("Y").to_timestamp("Y-DEC")
    defl_annual = defl_annual[~defl_annual.index.duplicated(keep="last")]

    real = gasto_nominal.copy()
    real = real[~real.index.duplicated(keep="last")]
    for col in real.columns:
        defl_aligned = defl_annual.reindex(real.index, method="ffill")
        valid = real[col].notna() & defl_aligned.notna()
        real.loc[valid, col] = real.loc[valid, col] / defl_aligned[valid] * 100

    real.columns = [c + "_real" for c in real.columns]
    return real


def _run_with_deflator(
    defl_type: str,
    deflator: pd.Series,
    pgb_annual: pd.DataFrame,
    imaef_monthly: pd.DataFrame,
    factors_df: pd.DataFrame,
    gasto_nominal: pd.DataFrame,
    emae_growth: pd.Series | None = None,
) -> dict:
    """Run full fiscal bridge analysis with a given deflator."""
    gasto_real = _deflate_gasto_annual(gasto_nominal, deflator)

    combined = gasto_nominal.join(gasto_real, how="outer")
    gasto_growth = compute_gasto_growth(combined)

    imaef_a = imaef_monthly[["imaef_factor"]].resample("YE").mean()
    imaef_a.index = imaef_a.index.to_period("Y").to_timestamp("Y-DEC")
    imaef_a.columns = ["imaef_annual"]

    gasto_cols = {
        "gasto_total": "gasto_publico_total_real_growth",
        "gasto_capital": "gasto_capital_real_growth",
        "fiscal_stance": "fiscal_stance",
        "gasto_corr_share": "gasto_corriente_share",
    }

    results = {}
    for label, gasto_col in gasto_cols.items():
        if gasto_col not in gasto_growth.columns:
            continue

        reg_s, diag_s = fit_bridge_simple_fiscal(
            pgb_annual, imaef_a, gasto_growth, gasto_col=gasto_col)
        reg_mf, diag_mf = fit_bridge_mf_fiscal(
            pgb_annual, factors_df, gasto_growth, gasto_col=gasto_col)

        # EMAE-controlled specification
        reg_s_emae = None
        diag_s_emae = None
        if emae_growth is not None:
            reg_s_emae, diag_s_emae = fit_bridge_simple_fiscal_emae(
                pgb_annual, imaef_a, gasto_growth, emae_growth, gasto_col=gasto_col)

        eval_df = evaluate_fiscal_bridge_recursive(
            pgb_annual, imaef_monthly, factors_df, gasto_growth,
            gasto_col=gasto_col, start_year=2010)

        if eval_df.empty:
            continue

        eval_df["simple_fiscal_abs"] = eval_df["simple_fiscal_error"].abs()
        eval_df["mf_fiscal_abs"] = eval_df["mf_fiscal_error"].abs()
        mae_s = eval_df["simple_fiscal_abs"].mean()
        mae_mf = eval_df["mf_fiscal_abs"].mean()

        y2024 = eval_df[eval_df["year"] == 2024]
        err2024 = y2024.iloc[0]["simple_fiscal_error"] if not y2024.empty else np.nan

        results[label] = {
            "mae_simple": mae_s,
            "mae_mf": mae_mf,
            "error_2024": err2024,
            "diag_simple": diag_s,
            "diag_mf": diag_mf,
            "diag_simple_emae": diag_s_emae,
            "eval_df": eval_df,
            "reg_simple": reg_s,
            "reg_mf": reg_mf,
            "reg_simple_emae": reg_s_emae,
            "gasto_col": gasto_col,
        }

    return results


def run() -> None:
    """Run fiscal bridge analysis comparing IPC vs spliced deflator, with EMAE control."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    pgb_annual = pd.read_parquet(ANALYTICS / "target_pgb_annual.parquet")
    imaef_monthly = pd.read_parquet(ANALYTICS / "imaef_monthly.parquet")
    factors_df = pd.read_parquet(ANALYTICS / "imaef_monthly.parquet")
    gasto_nominal = load_gasto_series()

    emae_growth = load_emae_annual()
    if emae_growth is not None:
        emae_growth = emae_growth.pct_change().dropna()
        logger.info(f"EMAE loaded: {len(emae_growth)} annual observations")

    deflators = {}

    ipc = pd.read_parquet(ANALYTICS / "ipc_deflator.parquet")
    ipc = ipc.drop_duplicates(subset=["date"], keep="last")
    ipc_series = ipc.set_index("date")["ipc_index"]
    ipc_series.index = pd.to_datetime(ipc_series.index)
    ipc_series = ipc_series[~ipc_series.index.duplicated(keep="last")]
    deflators["ipc"] = ipc_series

    try:
        spliced = _load_spliced_deflator()
        spliced = spliced[~spliced.index.duplicated(keep="last")]
        deflators["spliced"] = spliced
        logger.info("Spliced deflator loaded")
    except FileNotFoundError as e:
        logger.warning(str(e))

    all_results = {}
    comparison_rows = []

    for defl_type, deflator in deflators.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"  DEFLATOR: {defl_type.upper()}")
        logger.info(f"{'='*60}")

        results = _run_with_deflator(
            defl_type, deflator, pgb_annual, imaef_monthly,
            factors_df, gasto_nominal, emae_growth)
        all_results[defl_type] = results

        for label, res in results.items():
            logger.info(f"  {label}: MAE_simple={res['mae_simple']:.4f}, "
                        f"MAE_mf={res['mae_mf']:.4f}, err2024={res['error_2024']:+.4f}")

            # Simple fiscal (no EMAE)
            diag = res["diag_simple"]
            comparison_rows.append({
                "deflator": defl_type,
                "covariate": label,
                "spec": "simple",
                "mae_simple": res["mae_simple"],
                "mae_mf": res["mae_mf"],
                "error_2024": res["error_2024"],
                "r_squared": diag.get("r_squared", np.nan),
                "beta_imaef": diag.get("beta_imaef", np.nan),
                "beta_gasto": diag.get("beta_gasto", np.nan),
                "beta_emae": np.nan,
                "n_obs": diag.get("n_obs", np.nan),
            })

            suffix = f"_{defl_type}" if defl_type != "ipc" else ""
            pd.DataFrame([diag]).to_csv(
                ANALYTICS / f"bridge_simple_fiscal_{label}{suffix}_diagnostics.csv", index=False)
            diag_mf_csv = {k: v for k, v in res["diag_mf"].items() if not k.startswith("_")}
            pd.DataFrame([diag_mf_csv]).to_csv(
                ANALYTICS / f"bridge_mf_fiscal_{label}{suffix}_diagnostics.csv", index=False)

            # Simple fiscal + EMAE
            if res["diag_simple_emae"] is not None:
                diag_e = res["diag_simple_emae"]
                comparison_rows.append({
                    "deflator": defl_type,
                    "covariate": label,
                    "spec": "simple_emae",
                    "mae_simple": np.nan,
                    "mae_mf": np.nan,
                    "error_2024": np.nan,
                    "r_squared": diag_e.get("r_squared", np.nan),
                    "beta_imaef": diag_e.get("beta_imaef", np.nan),
                    "beta_gasto": diag_e.get("beta_gasto", np.nan),
                    "beta_emae": diag_e.get("beta_emae", np.nan),
                    "n_obs": diag_e.get("n_obs", np.nan),
                })
                pd.DataFrame([diag_e]).to_csv(
                    ANALYTICS / f"bridge_simple_fiscal_emae_{label}{suffix}_diagnostics.csv", index=False)

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(ANALYTICS / "deflator_comparison.csv", index=False)
    logger.info(f"\n{'='*60}")
    logger.info("  DEFLATOR COMPARISON")
    logger.info(f"{'='*60}")
    logger.info(comparison[["deflator", "covariate", "spec", "r_squared", "beta_gasto", "beta_emae", "n_obs"]].to_string(index=False))

    # Best model: prefer spliced + simple (with MAE), then spliced + simple_emae (by R²)
    spliced_simple = comparison[(comparison["deflator"] == "spliced") & (comparison["spec"] == "simple")]
    if not spliced_simple.empty:
        best_row = spliced_simple.loc[spliced_simple["mae_simple"].idxmin()]
    else:
        best_row = comparison.loc[comparison["mae_simple"].dropna().idxmin()]

    logger.info(f"\n  BEST: deflator={best_row['deflator']}, "
                f"covariate={best_row['covariate']}, "
                f"spec={best_row['spec']}, "
                f"MAE={best_row['mae_simple']:.4f}, "
                f"beta_gasto={best_row['beta_gasto']:+.4f}")

    # Also log EMAE spec if available
    spliced_emae = comparison[(comparison["deflator"] == "spliced") & (comparison["spec"] == "simple_emae")]
    if not spliced_emae.empty:
        for _, emae_row in spliced_emae.iterrows():
            logger.info(f"  EMAE ctrl: covariate={emae_row['covariate']}, "
                        f"R²={emae_row['r_squared']:.4f}, "
                        f"β_gasto={emae_row['beta_gasto']:+.4f}, "
                        f"β_emae={emae_row['beta_emae']:+.4f}")

    best_defl = best_row["deflator"]
    best_label = best_row["covariate"]
    best_res = all_results[best_defl][best_label]
    best_eval = best_res["eval_df"]
    best_diag_s = best_res["diag_simple"]
    best_gasto_col = best_res["gasto_col"]

    best_eval.to_csv(ANALYTICS / "eval_fiscal_recursive.csv", index=False)

    current_year = pd.Timestamp.today().year
    reg_full = best_res["reg_simple"]
    if reg_full is not None:
        gasto_growth_for_nc = _deflate_gasto_annual(
            gasto_nominal, deflators[best_defl])
        gasto_growth_for_nc = compute_gasto_growth(gasto_growth_for_nc)

        nc = nowcast_pgb_simple_fiscal(
            reg_full, imaef_monthly, gasto_growth_for_nc, current_year,
            gasto_col=best_gasto_col, bridge_diag=best_diag_s)
        pd.DataFrame([nc]).to_csv(ANALYTICS / "pgb_annual_nowcast_fiscal.csv", index=False)
        logger.info(f"  Nowcast {current_year} (deflator={best_defl}, fiscal={best_label}): "
                    f"{nc['nowcast']*100:.2f}%")


if __name__ == "__main__":
    run()
