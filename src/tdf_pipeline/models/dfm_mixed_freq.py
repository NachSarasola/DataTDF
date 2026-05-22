"""Dynamic Factor Model for TDF IMAEF — monthly indicators only.

v5: DFM estimated on monthly indicators ONLY (no PGB in state space).
    Block weights are hybrid: turismo from IIBB (8%, captures full
    footprint + spillover into commerce/transport/services), industria
    from PGB sectorial (accurate production share), demanda interna
    = remainder. This reflects TDF's actual economic structure.

Architecture:
    1. DFM: each monthly indicator loads on its assigned block factor.
       No quarterly target in the state space — eliminates circularity.
    2. Block weights = hybrid (IIBB turismo + PGB sectorial). Primary
       weight source for the IMAEF. Captures tourism spillover implicitly.
    3. IMAEF = weighted average of the 3 standardized block factors.
    4. Annual bridge: pgb_growth_annual ~ α + β * imaef_annual
       This R² is the honest measure of how well the IMAEF tracks the PGB.
    5. Nowcast of annual PGB = bridge prediction using partial-year IMAEF.

PGB sectorial weights (13_1_11), empirical (correlation) weights, and
Ridge weights are kept as diagnostics.

References:
    Bańbura & Modugno (2014), "Maximum Likelihood Estimation of Factor Models
    on Datasets with Arbitrary Pattern of Missing Data."
    Mariano & Murasawa (2003), "A New Coincident Index of Business Cycles
    Based on Monthly and Quarterly Series."
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

from tdf_pipeline.models.structural_breaks import (
    adjust_series_for_breaks,
    estimate_regime_specific_loadings,
    KNOWN_BREAKS,
)

logger = logging.getLogger(__name__)

ROOT_DIR  = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"

IMAEF_BASE_START = "2004-01-01"
IMAEF_BASE_END   = "2010-12-31"

FACTOR_BLOCKS = ["demanda_interna", "turismo", "industria_hidrocarburos"]

EQUAL_BLOCK_WEIGHTS = {b: 1.0 / len(FACTOR_BLOCKS) for b in FACTOR_BLOCKS}


# IIBB weights capture full economic footprint including tourism spillover
# (commerce, transport, services driven by tourism activity)
IIBB_BLOCK_WEIGHTS = {
    "demanda_interna": 0.55,
    "industria_hidrocarburos": 0.37,
    "turismo": 0.08,
}


def compute_hybrid_block_weights(
    pgb_sectoral_weights: dict[str, float],
    iibb_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Hybrid block weights: PGB sectorial + IIBB tourism spillover.

    Problem: PGB sectorial assigns only ~1.7% to tourism (sector H: hotels
    & restaurants). This ignores the massive spillover into commerce (G),
    transport (I), and services (O) — tourists buy, move, and consume.

    The IIBB weight for tourism (8%) already captures this full economic
    footprint because tourism-driven commerce pays IIBB taxes.

    Methodology:
    1. Take tourism weight from IIBB (captures full footprint including
       spillover into commerce, transport, services).
    2. Take industria weight from PGB sectorial (accurate production share,
       not distorted by tax exemptions like IIBB).
    3. Demanda interna = remainder (100% - turismo - industria).

    This is empirical (both sources are real data), pragmatic (reflects
    TDF's actual economic structure), and defensible.
    """
    if iibb_weights is None:
        iibb_weights = IIBB_BLOCK_WEIGHTS

    turismo_w = iibb_weights.get("turismo", 0.08)
    industria_w = pgb_sectoral_weights.get("industria_hidrocarburos", 0.56)
    demanda_w = pgb_sectoral_weights.get("demanda_interna", 0.42)

    # Scale industria and demanda to fill remaining space after tourism
    remaining = 1.0 - turismo_w
    total_prod = industria_w + demanda_w
    if total_prod <= 0:
        return {
            "turismo": turismo_w,
            "industria_hidrocarburos": remaining / 2,
            "demanda_interna": remaining / 2,
        }
    industria_final = remaining * (industria_w / total_prod)
    demanda_final = remaining * (demanda_w / total_prod)

    return {
        "turismo": round(turismo_w, 6),
        "industria_hidrocarburos": round(industria_final, 6),
        "demanda_interna": round(demanda_final, 6),
    }


def _load_pgb_block_weights() -> dict[str, float]:
    """Load block weights from PGB sectorial (diagnostic, not used in IMAEF v5)."""
    path = ANALYTICS / "imaef_block_weights_pgb.csv"
    if not path.exists():
        return dict(EQUAL_BLOCK_WEIGHTS)
    df = pd.read_csv(path)
    weights = dict(zip(df["block"], df["pgb_weight"]))
    total = sum(weights.values())
    if total <= 0:
        return dict(EQUAL_BLOCK_WEIGHTS)
    return {b: weights.get(b, 0.0) / total for b in FACTOR_BLOCKS}


def compute_empirical_block_weights(
    factors_df: pd.DataFrame,
    pgb_annual: pd.DataFrame,
) -> tuple[dict[str, float], dict]:
    """Diagnostic: factor-PGB correlation weights (non-circular).

    NOTE: These weights UNDERSTATE tourism's contribution because the
    block-diagonal DFM assigns tourism→commerce spillover to the
    demanda_interna factor, not the turismo factor. Use
    compute_hybrid_block_weights() for the primary IMAEF weights.
    """
    # Aggregate monthly factors to annual means
    factor_cols = [c for c in factors_df.columns if c.startswith("factor_")]
    f_annual = factors_df[factor_cols].resample("YE").mean()
    f_annual.index = f_annual.index.to_period("Y").to_timestamp("Y-DEC")

    # Align with annual PGB growth
    pgb = pgb_annual[["pgb_growth"]].copy()
    pgb.index = pd.to_datetime(pgb.index).to_period("Y").to_timestamp("Y-DEC")
    combined = f_annual.join(pgb, how="inner").dropna()

    if len(combined) < 5:
        logger.warning(f"Empirical weights: only {len(combined)} obs, using equal weights.")
        return dict(EQUAL_BLOCK_WEIGHTS), {}

    corrs: dict[str, float] = {}
    for col in factor_cols:
        # col = "factor_demanda_interna" → block = "demanda_interna"
        block = col.replace("factor_", "")
        c = float(combined[col].corr(combined["pgb_growth"]))
        corrs[block] = abs(c) if not np.isnan(c) else 0.0

    total = sum(corrs.values())
    if total <= 0:
        logger.warning("All correlations zero, using equal weights.")
        return dict(EQUAL_BLOCK_WEIGHTS), {"corrs": corrs, "n_obs": len(combined)}

    weights = {b: corrs.get(b, 0.0) / total for b in FACTOR_BLOCKS}
    diag = {
        "corrs": corrs,
        "n_obs": len(combined),
        "raw_correlations": {
            b: float(combined[f"factor_{b}"].corr(combined["pgb_growth"]))
            for b in FACTOR_BLOCKS
            if f"factor_{b}" in combined.columns
        },
    }
    return weights, diag


def compute_ridge_block_weights(
    indicators: pd.DataFrame,
    target_q: pd.DataFrame,
    label_to_block: dict[str, str],
    ridge_alpha: float = 1.0,
) -> tuple[dict[str, float], dict]:
    """Diagnostic: Ridge-based block weights (non-circular). Not used in IMAEF."""
    blocks_by_label: dict[str, list[str]] = {b: [] for b in FACTOR_BLOCKS}
    for col in indicators.columns:
        blk = label_to_block.get(col)
        if blk in blocks_by_label:
            blocks_by_label[blk].append(col)

    factor_q = {}
    for blk, cols in blocks_by_label.items():
        if not cols:
            continue
        sub = indicators[cols]
        sub = sub.fillna(sub.mean())
        sub_std = (sub - sub.mean()) / sub.std().replace(0, 1.0)
        pc = PCA(n_components=1).fit_transform(sub_std.values)[:, 0]
        s = pd.Series(pc, index=pd.DatetimeIndex(indicators.index))
        factor_q[blk] = s.resample("QE").mean()

    fac_df = pd.DataFrame(factor_q)
    tgt = target_q[["pgb_growth"]].copy()
    tgt.index = pd.DatetimeIndex(tgt.index) + pd.offsets.QuarterEnd(0)
    fac_df.index = fac_df.index + pd.offsets.QuarterEnd(0)
    combined = fac_df.join(tgt, how="inner").dropna()
    if len(combined) < 20:
        logger.warning("Ridge weights: insufficient overlap, using equal weights.")
        return dict(EQUAL_BLOCK_WEIGHTS), {"r_squared": np.nan, "n_obs": len(combined)}

    for blk in fac_df.columns:
        if combined[blk].corr(combined["pgb_growth"]) < 0:
            combined[blk] = -combined[blk]

    present = [b for b in FACTOR_BLOCKS if b in combined.columns]
    X = StandardScaler().fit_transform(combined[present].values)
    y = combined["pgb_growth"].values
    ridge = Ridge(alpha=ridge_alpha).fit(X, y)
    coefs = {b: float(c) for b, c in zip(present, ridge.coef_)}
    nn = {b: max(c, 0.0) for b, c in coefs.items()}
    total = sum(nn.values())
    weights = {b: nn.get(b, 0.0) / total for b in FACTOR_BLOCKS} if total > 0 else dict(EQUAL_BLOCK_WEIGHTS)
    diag = {
        "r_squared": float(ridge.score(X, y)),
        "n_obs": len(combined),
        "ridge_coefs": coefs,
    }
    return weights, diag


def fit_dfm(
    indicators: pd.DataFrame,
    target_q: pd.DataFrame,
    n_factors: int = 1,
    factor_order: int = 1,
    em_iter: int = 500,
    em_tol: float = 1e-5,
    adjust_for_breaks: bool = True,
) -> tuple:
    """Backward-compat wrapper: single-factor DFM for evaluation/news modules.

    The quarterly target is NOT included in the state space (v3 change).
    Kept for pseudo_realtime backward compatibility.

    Args:
        adjust_for_breaks: If True, pre-adjust series for structural breaks.
    """
    indicators_input = indicators
    if adjust_for_breaks:
        indicators_input, _ = adjust_series_for_breaks(indicators)
    ind_m = _prep_indicators(indicators_input)
    logger.info(
        f"Fitting single-factor DFM: {ind_m.shape[1]} monthly, "
        f"{n_factors} factor(s), AR order {factor_order}"
    )
    model = DynamicFactorMQ(
        endog=ind_m,
        n_dynamic_factors=n_factors,
        factor_orders=factor_order,
        idiosyncratic_ar1=True,
        standardize=True,
    )
    result = model.fit(method="em", maxiter=em_iter, tolerance=em_tol, disp=False)
    logger.info(f"EM converged: {result.mle_retvals.get('converged', 'unknown')}")
    return result, model


def _prep_indicators(indicators: pd.DataFrame) -> pd.DataFrame:
    """Align monthly index, drop zero-variance and nearly-all-NaN columns."""
    m_idx = pd.date_range(
        start=indicators.index.min(), end=indicators.index.max(), freq="ME"
    )
    ind_m = indicators.copy()
    ind_m.index = ind_m.index + pd.offsets.MonthEnd(0)
    ind_m = ind_m.reindex(m_idx)

    col_std = ind_m.std()
    drop_cols = col_std[col_std == 0].index.tolist()
    nan_frac = ind_m.isna().mean()
    drop_cols += nan_frac[nan_frac >= 0.95].index.tolist()
    drop_cols = list(set(drop_cols))
    if drop_cols:
        logger.warning(f"Dropping zero-variance / empty columns: {drop_cols}")
        ind_m = ind_m.drop(columns=drop_cols)
    return ind_m


def _load_blocks(meta_path: Path) -> dict[str, str]:
    meta = pd.read_csv(meta_path)
    return dict(zip(meta["label"], meta["block"]))


def fit_dfm_blocks(
    indicators: pd.DataFrame,
    target_q: pd.DataFrame | None = None,
    label_to_block: dict[str, str] | None = None,
    factor_order: int = 1,
    em_iter: int = 500,
    em_tol: float = 1e-5,
    adjust_for_breaks: bool = True,
) -> tuple:
    """Fit DFM with one factor per block, monthly indicators only.

    The quarterly target (target_q) is accepted for backward compatibility
    but is NOT included in the state space — the DFM is monthly-only.
    Block factors are estimated purely from the monthly indicator panel.

    Args:
        adjust_for_breaks: If True, pre-adjust series for structural breaks
            (COVID, exchange crises, policy shifts) before estimation.
    """
    if label_to_block is None:
        label_to_block = {}

    indicators_input = indicators
    if adjust_for_breaks:
        logger.info("Pre-adjusting indicators for structural breaks...")
        indicators_input, break_info = adjust_series_for_breaks(indicators)
        break_info_path = ANALYTICS / "structural_breaks_detected.csv"
        if not break_info.empty:
            break_info.to_csv(break_info_path, index=False)
            logger.info(f"Saved {len(break_info)} detected breaks to {break_info_path}")

    ind_m = _prep_indicators(indicators_input)

    factors_dict: dict[str, list[str]] = {}
    for col in ind_m.columns:
        blk = label_to_block.get(col)
        if blk is None:
            logger.warning(f"No block for {col}, dropping")
            ind_m = ind_m.drop(columns=[col])
            continue
        factors_dict[col] = [blk]

    logger.info(
        f"Fitting DFM-blocks (monthly-only): {ind_m.shape[1]} indicators, "
        f"3 named factors, AR order {factor_order}"
    )
    block_counts = pd.Series([blk for cols in factors_dict.values() for blk in cols]).value_counts()
    logger.info(f"Loadings per factor: {block_counts.to_dict()}")

    model = DynamicFactorMQ(
        endog=ind_m,
        factors=factors_dict,
        factor_orders=factor_order,
        idiosyncratic_ar1=True,
        standardize=True,
    )
    result = model.fit(method="em", maxiter=em_iter, tolerance=em_tol, disp=False)
    logger.info(f"EM converged: {result.mle_retvals.get('converged', 'unknown')}")
    return result, model


def _identify_secondary_loadings(
    indicators: pd.DataFrame,
    factors: pd.DataFrame,
    label_to_block: dict[str, str],
    threshold: float = 0.30,
) -> dict[str, list[str]]:
    """Identify secondary factor assignments based on cross-correlations.

    For each indicator, compute correlation with all 3 factors. If the
    secondary factor (non-assigned) has |corr| > threshold, allow dual loading.

    This captures reality: e.g., elec_uso_general responds to both industria
    and demanda; salario_comercio responds to demanda and turismo (spillover).
    """
    factors_dict: dict[str, list[str]] = {}
    n_dual = 0

    for col in indicators.columns:
        assigned_block = label_to_block.get(col)
        if assigned_block is None:
            continue

        corrs: dict[str, float] = {}
        for fcol in factors.columns:
            block_name = fcol.replace("factor_", "")
            aligned = indicators[[col]].join(factors[[fcol]], how="inner").dropna()
            if len(aligned) < 30:
                corrs[block_name] = 0.0
                continue
            c = float(aligned[col].corr(aligned[fcol]))
            corrs[block_name] = c if not np.isnan(c) else 0.0

        secondary_block = None
        secondary_corr = 0.0
        for block, c in corrs.items():
            if block != assigned_block and abs(c) > abs(secondary_corr):
                secondary_block = block
                secondary_corr = c

        if secondary_block is not None and abs(secondary_corr) > threshold:
            factors_dict[col] = [assigned_block, secondary_block]
            n_dual += 1
        else:
            factors_dict[col] = [assigned_block]

    logger.info(f"Relaxed loadings: {n_dual}/{len(factors_dict)} indicators with dual loadings")
    if n_dual > 0:
        dual_indicators = [col for col, flist in factors_dict.items() if len(flist) > 1]
        logger.info(f"  Dual-loaded: {dual_indicators[:10]}{'...' if len(dual_indicators) > 10 else ''}")
    return factors_dict


def fit_dfm_relaxed(
    indicators: pd.DataFrame,
    label_to_block: dict[str, str],
    factor_order: int = 1,
    em_iter: int = 500,
    em_tol: float = 1e-5,
    secondary_threshold: float = 0.30,
) -> tuple:
    """Fit DFM with relaxed block-diagonal structure.

    Each indicator loads on its assigned block factor PLUS a secondary factor
    if the cross-correlation exceeds the threshold. This captures the reality
    that many indicators respond to multiple economic dimensions.

    Two-pass approach:
    1. Run block-diagonal DFM to get initial factors
    2. Identify secondary loadings based on cross-correlations
    3. Re-estimate DFM with relaxed structure
    """
    logger.info("Pass 1: block-diagonal DFM for initial factors...")
    result_bd, _ = fit_dfm_blocks(
        indicators, None, label_to_block, factor_order, em_iter, em_tol,
        adjust_for_breaks=False,
    )

    smoothed = result_bd.states.smoothed
    factor_cols = [c for c in smoothed.columns if c in FACTOR_BLOCKS]
    idx = pd.PeriodIndex(smoothed.index, freq="M").to_timestamp("M")
    factors_init = pd.DataFrame(
        {c: smoothed[c].values for c in factor_cols}, index=idx
    )

    ind_m = _prep_indicators(indicators)
    factors_dict = _identify_secondary_loadings(
        ind_m, factors_init, label_to_block, threshold=secondary_threshold
    )

    logger.info("Pass 2: fitting relaxed DFM...")
    total_loadings = sum(len(f) for f in factors_dict.values())
    logger.info(f"  Total loadings: {total_loadings} (vs {len(factors_dict)} in block-diagonal)")

    model = DynamicFactorMQ(
        endog=ind_m,
        factors=factors_dict,
        factor_orders=factor_order,
        idiosyncratic_ar1=True,
        standardize=True,
    )
    result = model.fit(method="em", maxiter=em_iter, tolerance=em_tol, disp=False)
    logger.info(f"EM converged: {result.mle_retvals.get('converged', 'unknown')}")
    return result, model, factors_dict


def extract_factors(result, block_weights: dict[str, float]) -> pd.DataFrame:
    """Extract smoothed factors + aggregate IMAEF using PGB sectorial weights."""
    smoothed = result.states.smoothed
    factor_cols = [c for c in smoothed.columns if c in FACTOR_BLOCKS]
    if not factor_cols:
        factor_cols = list(smoothed.columns[:3])
        logger.warning(f"Factor cols not auto-detected, using {factor_cols}")

    idx = pd.PeriodIndex(smoothed.index, freq="M").to_timestamp("M")
    factors = pd.DataFrame(
        {c: smoothed[c].values for c in factor_cols}, index=idx
    )

    # Sign normalization: flip factor if average loading is negative
    for col in factors.columns:
        block_loadings = [
            float(result.params[n]) for n in result.param_names
            if n.startswith("loading.") and f".{col}->" in n
        ]
        if block_loadings and np.mean(block_loadings) < 0:
            factors[col] = -factors[col]

    base_mask = (factors.index >= IMAEF_BASE_START) & (factors.index <= IMAEF_BASE_END)
    factors_std = factors.copy()
    for col in factors.columns:
        base = factors[col][base_mask]
        mu, sd = base.mean(), base.std()
        if sd == 0 or np.isnan(sd):
            sd = 1.0
        factors_std[col] = (factors[col] - mu) / sd

    weights = {col: block_weights.get(col, 1 / len(factor_cols)) for col in factors.columns}
    w_sum = sum(weights.values())
    weights = {k: v / w_sum for k, v in weights.items()}
    imaef_factor = sum(factors_std[col] * w for col, w in weights.items())

    imaef_level = imaef_factor.cumsum()
    imaef_level = imaef_level - imaef_level[base_mask].mean() + 100.0

    out = factors_std.copy()
    out.columns = [f"factor_{c}" for c in out.columns]
    out["imaef_factor"] = imaef_factor
    out["imaef_level"]  = imaef_level
    out["imaef_yoy"]    = imaef_factor.rolling(12).mean().diff(12)

    logger.info(
        f"IMAEF: {len(factors_std.columns)} factors, "
        f"last level={out['imaef_level'].dropna().iloc[-1]:.2f}, "
        f"weights={weights}"
    )
    return out


def aggregate_imaef_annual(imaef_monthly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly IMAEF to annual averages for the bridge regression."""
    imaef = imaef_monthly[["imaef_factor"]].copy()
    imaef.index = pd.to_datetime(imaef.index)
    annual = imaef.resample("YE").mean()
    annual.index = annual.index.to_period("Y").to_timestamp("Y-DEC")
    annual.columns = ["imaef_annual"]
    return annual


def fit_bridge_pgb_annual(
    pgb_annual: pd.DataFrame,
    imaef_annual: pd.DataFrame,
) -> tuple[LinearRegression, dict]:
    """OLS bridge: pgb_growth_annual ~ α + β * imaef_annual.

    The R² from this regression is the honest measure of how much the
    IMAEF explains annual PGB variation. Kept as baseline comparison.
    """
    pgb = pgb_annual[["pgb_growth"]].dropna().copy()
    pgb.index = pd.to_datetime(pgb.index)
    pgb.index = pgb.index.to_period("Y").to_timestamp("Y-DEC")

    imaef_a = imaef_annual[["imaef_annual"]].copy()
    combined = pgb.join(imaef_a, how="inner").dropna()

    if len(combined) < 5:
        logger.warning(f"Bridge: only {len(combined)} obs for regression.")
        return None, {"r_squared": np.nan, "n_obs": len(combined)}

    X = combined[["imaef_annual"]].values
    y = combined["pgb_growth"].values
    reg = LinearRegression().fit(X, y)
    r2 = float(reg.score(X, y))
    # df-corrected: sqrt(SSR / (n - p - 1)), p=1 predictor + implicit intercept
    _resid = y - reg.predict(X)
    resid_std = float(np.sqrt(np.sum(_resid ** 2) / max(len(y) - 2, 1)))

    x_vals = X[:, 0]
    x_mean = float(np.mean(x_vals))
    x_sxx  = float(np.sum((x_vals - x_mean) ** 2))

    diag = {
        "r_squared": r2,
        "n_obs": len(combined),
        "intercept": float(reg.intercept_),
        "beta_imaef": float(reg.coef_[0]),
        "residual_std": resid_std,
        # For prediction-interval leverage computation in nowcast_pgb_annual
        "x_train_mean": x_mean,
        "x_train_sxx":  x_sxx,
    }
    logger.info(
        f"Bridge PGB annual (simple): R²={r2:.4f}, n={len(combined)}, "
        f"β={diag['beta_imaef']:.4f}, σε={resid_std:.4f}"
    )
    return reg, diag


def _build_factor_annual_matrix(
    factors_df: pd.DataFrame,
    pgb_annual: pd.DataFrame,
    include_lags: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build X, y, and feature names for multi-factor bridge.

    Features: F1, F2, F3 (annual means) + optionally F1_lag1, F2_lag1, F3_lag1.
    """
    factor_cols = [c for c in factors_df.columns if c.startswith("factor_")]
    f_annual = factors_df[factor_cols].resample("YE").mean()
    f_annual.index = f_annual.index.to_period("Y").to_timestamp("Y-DEC")

    pgb = pgb_annual[["pgb_growth"]].copy()
    pgb.index = pd.to_datetime(pgb.index)
    pgb.index = pgb.index.to_period("Y").to_timestamp("Y-DEC")

    combined = f_annual.join(pgb, how="inner").dropna()

    feature_names = [c.replace("factor_", "") for c in factor_cols]
    X_cols = factor_cols.copy()

    if include_lags and len(combined) > 1:
        for c in factor_cols:
            lag_name = f"{c}_lag1"
            combined[lag_name] = combined[c].shift(1)
            X_cols.append(lag_name)
            feature_names.append(c.replace("factor_", "") + "_lag1")

    combined = combined.dropna()
    if len(combined) < 5:
        return np.array([]), np.array([]), []

    X = combined[X_cols].values
    y = combined["pgb_growth"].values
    return X, y, feature_names


def fit_bridge_multifactor(
    factors_df: pd.DataFrame,
    pgb_annual: pd.DataFrame,
    alpha: float = 1.0,
) -> tuple[Ridge, dict]:
    """Multi-factor Ridge bridge: pgb_growth ~ Ridge(F1, F2, F3, F1_lag, F2_lag, F3_lag).

    Uses individual factors (not aggregated IMAEF) plus their 1-year lags.
    Ridge regularization prevents overfitting with only 21 annual observations.
    The alpha parameter controls regularization strength.

    Returns the fitted Ridge model and diagnostics.
    """
    X, y, feature_names = _build_factor_annual_matrix(factors_df, pgb_annual, include_lags=True)
    if len(y) < 5:
        logger.warning(f"Multi-factor bridge: only {len(y)} usable obs.")
        return None, {"r_squared": np.nan, "n_obs": len(y), "alpha": alpha, "features": []}

    ridge = Ridge(alpha=alpha).fit(X, y)
    r2 = float(ridge.score(X, y))
    # df-corrected: sqrt(SSR / (n - p - 1)) — Ridge doesn't give exact df, but
    # using n - p - 1 is the standard approximation; with n≈20, p=6 this matters.
    _resid_mf = y - ridge.predict(X)
    resid_std = float(np.sqrt(np.sum(_resid_mf ** 2) / max(len(y) - X.shape[1] - 1, 1)))

    coefs = {name: float(c) for name, c in zip(feature_names, ridge.coef_)}

    # Ridge leverage matrix (XᵀX + αI)⁻¹ — used for prediction CI computation.
    # Generalised hat diagonal: h = x0ᵀ A⁻¹ x0  where A = XᵀX + αI
    XtX = X.T @ X
    ridge_inv = np.linalg.inv(XtX + alpha * np.eye(X.shape[1]))

    diag = {
        "r_squared": r2,
        "n_obs": len(y),
        "alpha": alpha,
        "residual_std": resid_std,
        "features": feature_names,
        "coefficients": coefs,
        "intercept": float(ridge.intercept_),
        # For prediction-interval leverage in nowcast_pgb_multifactor (not CSV-serializable)
        "_ridge_inv": ridge_inv,
        "_n_features": X.shape[1],
    }
    logger.info(f"Bridge PGB annual (multi-factor Ridge, α={alpha}): R²={r2:.4f}, n={len(y)}")
    for name, coef in sorted(coefs.items(), key=lambda x: -abs(x[1])):
        logger.info(f"  {name:<25s}  β={coef:+.4f}")
    return ridge, diag


def nowcast_pgb_multifactor(
    reg: Ridge,
    factors_df: pd.DataFrame,
    current_year: int,
    residual_std: float | None = None,
    ci_alpha: float = 0.10,
    bridge_diag: dict | None = None,
) -> dict:
    """Nowcast annual PGB growth from partial-year monthly factors using multi-factor bridge.

    Uses available months in current_year to estimate annual factor means,
    then applies the Ridge coefficients. For lags, uses previous year's annual factors.

    CI uses a Ridge-generalised prediction interval with t-distribution (n - p - 1 df).
    The leverage term h = x0ᵀ (XᵀX + αI)⁻¹ x0 accounts for extreme predictor values
    (e.g., 2026 industry factor near -2 std widens the CI substantially).
    """
    from scipy.stats import t as scipy_t

    if reg is None:
        return {"year": current_year, "nowcast": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "months_observed": 0}

    factor_cols = [c for c in factors_df.columns if c.startswith("factor_")]
    year_data = factors_df[factor_cols][factors_df.index.year == current_year].dropna()

    if year_data.empty:
        return {"year": current_year, "nowcast": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "months_observed": 0}

    # Annual factor estimates from partial-year data
    factor_means = year_data.mean().to_dict()

    # Previous year's annual factors for lags
    prev_year = current_year - 1
    prev_data = factors_df[factor_cols][factors_df.index.year == prev_year].dropna()
    prev_means = prev_data.mean().to_dict() if not prev_data.empty else {}

    # Build feature vector matching the training features
    feature_names = getattr(reg, "feature_names_in_", None)
    if feature_names is None:
        n_coefs = len(reg.coef_)
        if n_coefs == len(factor_cols):
            feature_names = factor_cols
        elif n_coefs == 2 * len(factor_cols):
            feature_names = factor_cols + [f"{c}_lag1" for c in factor_cols]
        else:
            return {"year": current_year, "nowcast": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                    "months_observed": len(year_data)}

    x_nowcast = []
    for fname in feature_names:
        if fname.endswith("_lag1"):
            base = fname.replace("_lag1", "")
            val = prev_means.get(base, 0.0)
        else:
            val = factor_means.get(fname, 0.0)
        x_nowcast.append(val)

    x_arr = np.array(x_nowcast)
    nowcast = float(reg.predict([x_nowcast])[0])
    n_months = len(year_data)

    # Prediction SE: residual_std * sqrt(1 + leverage)
    # Leverage: h = x0ᵀ (XᵀX + αI)⁻¹ x0  (Ridge generalised hat diagonal)
    if residual_std is not None and residual_std > 0:
        leverage = 0.0
        n_train = 20  # fallback
        p = len(x_arr)
        if bridge_diag is not None:
            ridge_inv = bridge_diag.get("_ridge_inv")
            n_train = bridge_diag.get("n_obs", 20)
            p = bridge_diag.get("_n_features", len(x_arr))
            if ridge_inv is not None:
                inv_mat = np.asarray(ridge_inv)
                leverage = float(x_arr @ inv_mat @ x_arr)
        se_nowcast = residual_std * np.sqrt(1.0 + leverage)
        df = max(n_train - p - 1, 1)
    else:
        se_nowcast = 0.05
        df = 18

    t_crit = scipy_t.ppf(1 - ci_alpha / 2, df=df)
    ci_low  = nowcast - t_crit * se_nowcast
    ci_high = nowcast + t_crit * se_nowcast

    return {
        "year": current_year,
        "months_observed": n_months,
        "nowcast": nowcast,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "se_nowcast": se_nowcast,
        "leverage": float(leverage) if residual_std else np.nan,
        "t_df": df,
    }


def nowcast_pgb_annual(
    reg: LinearRegression,
    imaef_monthly: pd.DataFrame,
    current_year: int,
    residual_std: float | None = None,
    ci_alpha: float = 0.10,
    bridge_diag: dict | None = None,
) -> dict:
    """Nowcast annual PGB growth from partial-year monthly IMAEF.

    CI uses the correct OLS prediction interval with t-distribution and the
    leverage term for the predictor:
        se = residual_std * sqrt(1 + 1/n + (x0 - x̄)² / Sxx)
    with t(n-2) critical value.

    The old `sqrt(12/n_months)` coverage factor is NOT applied: the evaluation
    already uses partial-year IMAEF as the predictor, so partial-year uncertainty
    is captured in the training residuals.

    Args:
        residual_std: Residual std from bridge regression. If None, uses 0.05.
        ci_alpha: CI width (0.10 = 90% CI).
        bridge_diag: Full diagnostic dict from fit_bridge_pgb_annual (for leverage).
    """
    from scipy.stats import t as scipy_t

    imaef = imaef_monthly[["imaef_factor"]].copy()
    imaef.index = pd.to_datetime(imaef.index)
    year_data = imaef[imaef.index.year == current_year].dropna()

    if year_data.empty or reg is None:
        return {"year": current_year, "nowcast": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "months_observed": 0}

    imaef_partial = float(year_data["imaef_factor"].mean())
    nowcast = float(reg.predict([[imaef_partial]])[0])
    n_months = len(year_data)

    # OLS prediction interval: residual_std * sqrt(1 + 1/n + leverage)
    n_train = bridge_diag.get("n_obs", 20) if bridge_diag else 20
    x_mean  = bridge_diag.get("x_train_mean", 0.0) if bridge_diag else 0.0
    x_sxx   = bridge_diag.get("x_train_sxx",  1.0) if bridge_diag else 1.0

    leverage = (imaef_partial - x_mean) ** 2 / x_sxx if x_sxx > 0 else 0.0

    s = residual_std if (residual_std is not None and residual_std > 0) else 0.05
    se_nowcast = s * np.sqrt(1.0 + 1.0 / n_train + leverage)

    df = max(n_train - 2, 1)
    t_crit = scipy_t.ppf(1 - ci_alpha / 2, df=df)
    ci_low  = nowcast - t_crit * se_nowcast
    ci_high = nowcast + t_crit * se_nowcast

    return {
        "year": current_year,
        "imaef_partial_mean": imaef_partial,
        "months_observed": n_months,
        "nowcast": nowcast,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "se_nowcast": se_nowcast,
        "leverage": float(leverage),
        "t_df": df,
    }


def aggregate_imaef_quarterly(imaef_monthly: pd.DataFrame) -> pd.DataFrame:
    """Mean of monthly IMAEF within each quarter-end period."""
    imaef = imaef_monthly[["imaef_factor"]].copy()
    imaef.index = pd.to_datetime(imaef.index)
    quarterly = imaef.resample("QE").mean()
    quarterly.index = quarterly.index.to_period("Q").to_timestamp("Q")
    quarterly.columns = ["imaef_quarterly"]
    return quarterly


def fit_bridge_pgb_quarterly(
    target_q: pd.DataFrame,
    imaef_quarterly: pd.DataFrame,
    maxlags_hac: int = 4,
    shock_dummies: list[str] | None = None,
) -> tuple:
    """OLS bridge: pgb_growth_q ~ α + β·imaef_q [+ shock dummies], HAC SEs.

    Quarterly frequency (n≈80) gives enough degrees of freedom for real inference.
    HAC SEs account for autocorrelation in residuals (aggregation from monthly DFM
    introduces MA structure in regression errors).

    Replaces the annual bridge (n=21) as the primary inference target.
    The annual PGB remains as a reconciliation anchor only.

    Args:
        shock_dummies: List of "YYYY-QN" quarters to include as pulse dummies
            (e.g., ["2020-Q2", "2024-Q1"]). Dummies are impulse indicators (1 only
            in that quarter). They handle outlier residuals WITHOUT removing the
            actual contractions from the IMAEF — the index remains unmodified.
            In recursive evaluation, only activate dummies known at each fold's
            training cutoff (no look-ahead).

    Returns (statsmodels fitted model, diagnostics dict).
    """
    if shock_dummies is None:
        shock_dummies = ["2020Q2", "2024Q1"]

    tq = target_q[["pgb_growth"]].copy()
    tq.index = pd.to_datetime(tq.index)
    tq.index = tq.index.to_period("Q").to_timestamp("Q")

    iq = imaef_quarterly[["imaef_quarterly"]].copy()
    combined = tq.join(iq, how="inner").dropna()

    # Add pulse dummies — impulse indicators (1 only in the shock quarter).
    # This handles outlier residuals without touching the IMAEF level.
    active_dummies: list[str] = []
    for dq in shock_dummies:
        try:
            dummy_ts = pd.Period(dq, freq="Q").to_timestamp("Q")
        except Exception:
            logger.warning("Invalid shock dummy period '%s', skipping.", dq)
            continue
        col_name = f"d_{dq.replace('-', '')}"
        combined[col_name] = (combined.index == dummy_ts).astype(float)
        if combined[col_name].sum() > 0:
            active_dummies.append(col_name)

    n = len(combined)
    p = 1 + len(active_dummies)  # slope + dummy slopes (intercept added by sm)
    if n < p + 4:
        logger.warning("Quarterly bridge: only %d obs for %d params, skipping.", n, p + 1)
        return None, {"r_squared": np.nan, "n_obs": n}

    y = combined["pgb_growth"].values
    X_cols = ["imaef_quarterly"] + active_dummies
    X = sm.add_constant(combined[X_cols].values, has_constant="add")
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags_hac})

    sse = float(np.sum(model.resid ** 2))
    df_resid = max(n - p - 1, 1)
    residual_std = float(np.sqrt(sse / df_resid))

    beta_imaef_idx = 1  # index in params: [const, beta_imaef, *dummy_coefs]
    diag: dict = {
        "r_squared":        float(model.rsquared),
        "r_squared_adj":    float(model.rsquared_adj),
        "n_obs":            n,
        "df_resid":         df_resid,
        "intercept":        float(model.params[0]),
        "beta_imaef":       float(model.params[beta_imaef_idx]),
        "se_intercept_hac": float(model.bse[0]),
        "se_beta_hac":      float(model.bse[beta_imaef_idx]),
        "t_beta":           float(model.tvalues[beta_imaef_idx]),
        "p_beta":           float(model.pvalues[beta_imaef_idx]),
        "residual_std":     residual_std,
        "hac_maxlags":      maxlags_hac,
        "shock_dummies":    ",".join(active_dummies),
        # Internal: for prediction leverage computation in nowcast_pgb_quarterly
        "_x_train_mean":    float(combined["imaef_quarterly"].mean()),
        "_x_train_sxx":     float(
            ((combined["imaef_quarterly"] - combined["imaef_quarterly"].mean()) ** 2).sum()
        ),
    }
    logger.info(
        "Bridge PGB quarterly (HAC maxlags=%d, dummies=%s): "
        "R²=%.4f, R²adj=%.4f, n=%d, df=%d, "
        "β=%.4f, t=%.2f, p=%.4f, σε=%.4f",
        maxlags_hac, active_dummies or "none",
        diag["r_squared"], diag["r_squared_adj"], n, df_resid,
        diag["beta_imaef"], diag["t_beta"], diag["p_beta"], residual_std,
    )
    return model, diag


def nowcast_pgb_quarterly(
    model: object,
    imaef_monthly: pd.DataFrame,
    bridge_diag: dict,
    target_q: pd.DataFrame | None = None,
    ci_alpha: float = 0.10,
) -> pd.DataFrame:
    """Nowcast quarterly VABk growth for every quarter with ≥1 IMAEF month available.

    For each quarter uses the mean of available monthly IMAEF values as predictor.
    Shock dummies (from bridge_diag) are set to 0 for out-of-sample quarters —
    the bridge already absorbed those residuals in-sample; nowcast quarters are clean.
    Prediction interval: OLS formula with t-distribution and leverage term.
    """
    from scipy.stats import t as scipy_t

    imaef = imaef_monthly[["imaef_factor"]].copy()
    imaef.index = pd.to_datetime(imaef.index)
    imaef["_quarter"] = imaef.index.to_period("Q")

    n_train  = bridge_diag.get("n_obs", 80)
    resid_s  = bridge_diag.get("residual_std", 0.05)
    df_resid = bridge_diag.get("df_resid", max(n_train - 2, 1))
    x_mean   = bridge_diag.get("_x_train_mean", 0.0)
    x_sxx    = bridge_diag.get("_x_train_sxx", 1.0)

    # Number of regressors = 1 (IMAEF) + n_dummies; const added by sm.add_constant
    shock_str = bridge_diag.get("shock_dummies", "")
    n_dummies = len([s for s in shock_str.split(",") if s]) if shock_str else 0
    n_regressors = 1 + n_dummies  # IMAEF slope + dummy slopes

    actual_dict = {}
    if target_q is not None and "pgb_growth" in target_q.columns:
        tq = target_q.copy()
        if "date" in tq.columns:
            tq["_quarter_str"] = pd.to_datetime(tq["date"]).dt.to_period("Q").astype(str)
            actual_dict = dict(zip(tq["_quarter_str"], tq["pgb_growth"]))
        elif pd.api.types.is_datetime64_any_dtype(tq.index):
            tq["_quarter_str"] = tq.index.to_period("Q").astype(str)
            actual_dict = dict(zip(tq["_quarter_str"], tq["pgb_growth"]))

    rows = []
    for q_period, grp in imaef.groupby("_quarter"):
        obs = grp["imaef_factor"].dropna()
        if obs.empty:
            continue
        imaef_q_val = float(obs.mean())
        # x0: [const=1, imaef, dummy1=0, dummy2=0, ...]
        x0 = np.array([1.0, imaef_q_val] + [0.0] * n_dummies)
        nowcast_val = float(model.predict(x0)[0])

        # OLS prediction interval using only the IMAEF leverage (dummies=0 → no leverage)
        lev = (imaef_q_val - x_mean) ** 2 / x_sxx if x_sxx > 0 else 0.0
        se = resid_s * np.sqrt(1.0 + 1.0 / n_train + lev)
        t_crit = scipy_t.ppf(1 - ci_alpha / 2, df=df_resid)
        ci_low  = nowcast_val - t_crit * se
        ci_high = nowcast_val + t_crit * se

        q_str = str(q_period)
        rows.append({
            "target_quarter":  q_str,
            "months_observed": int(obs.count()),
            "imaef_quarterly": imaef_q_val,
            "nowcast":         nowcast_val,
            "ci_low":          ci_low,
            "ci_high":         ci_high,
            "se_nowcast":      float(se),
            "pgb_growth_actual": actual_dict.get(q_str, np.nan),
        })

    return pd.DataFrame(rows)


def nowcast_vab(result, target_q: pd.DataFrame) -> pd.DataFrame:
    """Quarterly VABk nowcast from Kalman predictions (kept for legacy use)."""
    pred = result.get_prediction()
    pm = pred.predicted_mean
    pci = pred.conf_int(alpha=0.5)

    if "pgb_growth" not in pm.columns:
        return pd.DataFrame()

    q_mask = pm.index.month.isin([3, 6, 9, 12])
    pgb_nc  = pm["pgb_growth"][q_mask]
    ci_low  = pci["lower pgb_growth"][q_mask]
    ci_high = pci["upper pgb_growth"][q_mask]

    actual_ser = target_q["pgb_growth"].copy()
    actual_ser.index = actual_ser.index.to_period("Q")

    rows = []
    for period in pgb_nc.index:
        q_period = pd.Period(period, "Q")
        actual = actual_ser.get(q_period, np.nan)
        rows.append({
            "target_quarter": str(q_period),
            "pgb_growth_actual": float(actual) if pd.notna(actual) else np.nan,
            "nowcast": float(pgb_nc.loc[period]),
            "ci_low": float(ci_low.loc[period]),
            "ci_high": float(ci_high.loc[period]),
        })
    return pd.DataFrame(rows)


def extract_loadings(result, label_to_block: dict[str, str]) -> pd.DataFrame:
    """Extract factor loadings with sign normalization."""
    rows = []
    for name in result.param_names:
        if "loading" not in name.lower():
            continue
        try:
            after_dot = name.split(".", 1)[1]
            factor_name, var_name = after_dot.split("->", 1)
        except (IndexError, ValueError):
            factor_name = var_name = name
        rows.append({
            "param": name,
            "factor": factor_name.strip(),
            "variable": var_name.strip(),
            "block": label_to_block.get(var_name.strip(), "target_or_other"),
            "loading": float(result.params[name]),
        })
    df = pd.DataFrame(rows)
    for factor_name, grp in df.groupby("factor"):
        if grp["loading"].mean() < 0:
            df.loc[grp.index, "loading"] = -df.loc[grp.index, "loading"]
    return df.sort_values("loading", key=lambda s: s.abs(), ascending=False)


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators = pd.read_parquet(ANALYTICS / "indicators_m.parquet")
    label_to_block = _load_blocks(ANALYTICS / "modeling_transforms.csv")
    pgb_path = ANALYTICS / "target_pgb_annual.parquet"
    pgb_annual = pd.read_parquet(pgb_path) if pgb_path.exists() else None

    # DFM: monthly indicators only (no PGB in state space)
    result, model = fit_dfm_blocks(indicators, None, label_to_block, factor_order=1)

    # Relaxed DFM (dual loadings)
    try:
        result_relaxed, _, relaxed_dict = fit_dfm_relaxed(
            indicators, label_to_block, factor_order=1, secondary_threshold=0.30
        )
        logger.info("Relaxed DFM fitted successfully")
    except Exception as e:
        logger.warning(f"Relaxed DFM failed: {e}")
        result_relaxed = None
        relaxed_dict = None

    # Step 1: extract factors with equal weights (needed for any weight computation)
    # Use relaxed result if available (better variance explained)
    result_for_factors = result_relaxed if result_relaxed is not None else result
    factors_equal = extract_factors(result_for_factors, EQUAL_BLOCK_WEIGHTS)

    # Compare variance explained
    if result_relaxed is not None:
        smoothed_bd = result.states.smoothed
        smoothed_rx = result_relaxed.states.smoothed
        # Variance explained: sum of squared fitted values / total variance
        for fcol in FACTOR_BLOCKS:
            if fcol in smoothed_bd.columns and fcol in smoothed_rx.columns:
                var_bd = float(smoothed_bd[fcol].var())
                var_rx = float(smoothed_rx[fcol].var())
                logger.info(f"  Factor {fcol}: BD var={var_bd:.4f}, RX var={var_rx:.4f}")

    # Step 2: compute all weight sources
    # 2a. PGB sectorial weights (from 13_1_11)
    pgb_sectoral_weights = _load_pgb_block_weights()

    # 2b. Hybrid weights (PRIMARY for IMAEF v5):
    #     - Turismo from IIBB (8%, captures full footprint + spillover)
    #     - Industria from PGB sectorial (accurate production share)
    #     - Demanda interna = remainder
    block_weights = compute_hybrid_block_weights(pgb_sectoral_weights)
    logger.info("IMAEF hybrid block weights (PRIMARY, IIBB turismo + PGB sectorial):")
    for blk, w in sorted(block_weights.items(), key=lambda x: -x[1]):
        logger.info(f"  {blk:<28s}  weight={w:.4f}  ({w*100:.1f}%)")

    # 2c. Empirical (correlation) weights — diagnostic only
    w_diag: dict = {}
    if pgb_annual is not None:
        emp_weights, w_diag = compute_empirical_block_weights(factors_equal, pgb_annual)
        logger.info("Empirical weights (diagnostic, |corr| with annual PGB):")
        for blk, w in sorted(emp_weights.items(), key=lambda x: -x[1]):
            raw_c = w_diag.get("raw_correlations", {}).get(blk, np.nan)
            logger.info(f"  {blk:<28s}  weight={w:.4f}  raw_corr={raw_c:+.3f}")

    # 2d. Ridge weights — diagnostic only
    target_q_path = ANALYTICS / "target_vabk_q.parquet"
    ridge_weights: dict[str, float] = dict(EQUAL_BLOCK_WEIGHTS)
    ridge_diag: dict = {"r_squared": np.nan}
    if target_q_path.exists():
        target_q = pd.read_parquet(target_q_path)
        ridge_weights, ridge_diag = compute_ridge_block_weights(indicators, target_q, label_to_block)
        logger.info(f"Ridge weights (diagnostic): {ridge_weights} (R²={ridge_diag['r_squared']:.3f})")

    # Step 3: re-aggregate IMAEF with hybrid weights
    factors_df = extract_factors(result_for_factors, block_weights)
    factors_df.to_parquet(ANALYTICS / "imaef_monthly.parquet")
    factors_df.to_csv(ANALYTICS / "imaef_monthly.csv")
    logger.info(f"Saved IMAEF: {factors_df.shape}")

    # Persist all weight comparisons
    pd.DataFrame([
        {
            "block": b,
            "hybrid_weight":         block_weights.get(b, np.nan),
            "pgb_sectoral_weight":   pgb_sectoral_weights.get(b, np.nan),
            "empirical_weight":      emp_weights.get(b, np.nan) if pgb_annual is not None else np.nan,
            "ridge_weight":          ridge_weights.get(b, np.nan),
            "iibb_weight":           IIBB_BLOCK_WEIGHTS.get(b, np.nan),
            "raw_corr_with_pgb":     w_diag.get("raw_correlations", {}).get(b, np.nan),
        }
        for b in FACTOR_BLOCKS
    ]).to_csv(ANALYTICS / "imaef_block_weights.csv", index=False)

    loadings = extract_loadings(result_for_factors, label_to_block)
    loadings.to_csv(ANALYTICS / "dfm_loadings.csv", index=False)
    logger.info(f"Saved loadings: {len(loadings)} params")
    for f in loadings["factor"].unique():
        top = loadings[loadings["factor"] == f].head(5)
        logger.info(f"Top loadings for '{f}':")
        for _, row in top.iterrows():
            logger.info(f"  {row['loading']:+.3f}  {row['variable']:<35s} [{row['block']}]")

    # Regime-specific loadings (diagnostic: assess loading stability across breaks)
    try:
        regime_loadings = estimate_regime_specific_loadings(indicators)
        if not regime_loadings.empty:
            regime_loadings.to_csv(ANALYTICS / "dfm_loadings_by_regime.csv", index=False)
            n_regimes = regime_loadings["regime"].nunique()
            logger.info(f"Saved regime-specific loadings: {n_regimes} regimes")
    except Exception as e:
        logger.warning(f"Regime-specific loadings skipped: {e}")

    # Annual bridge: IMAEF → PGB annual
    if pgb_annual is not None:
        imaef_annual = aggregate_imaef_annual(factors_df)

        # Simple bridge (baseline)
        reg_simple, bridge_diag = fit_bridge_pgb_annual(pgb_annual, imaef_annual)
        _csv_simple = {k: v for k, v in bridge_diag.items() if not k.startswith("_")}
        pd.DataFrame([_csv_simple]).to_csv(ANALYTICS / "bridge_pgb_diagnostics.csv", index=False)

        # Multi-factor Ridge bridge (primary)
        reg_mf, bridge_mf_diag = fit_bridge_multifactor(factors_df, pgb_annual, alpha=0.1)
        if reg_mf is not None:
            _csv_mf = {k: v for k, v in bridge_mf_diag.items() if not k.startswith("_")}
            pd.DataFrame([_csv_mf]).to_csv(ANALYTICS / "bridge_pgb_multifactor_diagnostics.csv", index=False)
            logger.info(f"Bridge comparison: simple R²={bridge_diag.get('r_squared', np.nan):.4f}, "
                        f"multi-factor R²={bridge_mf_diag.get('r_squared', np.nan):.4f}")

        # Nowcast with multi-factor bridge (primary)
        reg_nowcast = reg_mf if reg_mf is not None else reg_simple
        resid_std = bridge_mf_diag.get("residual_std") if reg_mf is not None else bridge_diag.get("residual_std")

        if reg_nowcast is not None:
            current_year = pd.Timestamp.today().year
            if reg_mf is not None:
                nc = nowcast_pgb_multifactor(reg_mf, factors_df, current_year,
                                             residual_std=bridge_mf_diag.get("residual_std"),
                                             bridge_diag=bridge_mf_diag)
            else:
                nc = nowcast_pgb_annual(reg_simple, factors_df, current_year,
                                        residual_std=bridge_diag.get("residual_std"),
                                        bridge_diag=bridge_diag)
            logger.info(f"PGB nowcast {current_year}: {nc.get('nowcast', 'N/A'):.4f} "
                        f"({nc.get('months_observed', 0)} months, "
                        f"CI=[{nc.get('ci_low', 'N/A'):.2f}, {nc.get('ci_high', 'N/A'):.2f}])")
            pd.DataFrame([nc]).to_csv(ANALYTICS / "pgb_annual_nowcast.csv", index=False)

    # Quarterly bridge: IMAEF → VABk quarterly (n≈80, primary inference target).
    # This is the statistically valid bridge: enough df for real t-tests and HAC SEs.
    # The annual bridge above is kept only as a reconciliation anchor (n=21).
    imaef_q = aggregate_imaef_quarterly(factors_df)
    _tq_path = ANALYTICS / "target_vabk_q.parquet"
    if _tq_path.exists():
        _target_q = pd.read_parquet(_tq_path)
        model_q, bridge_q_diag = fit_bridge_pgb_quarterly(_target_q, imaef_q, maxlags_hac=4)
        _diag_q_csv = {k: v for k, v in bridge_q_diag.items() if not k.startswith("_")}
        pd.DataFrame([_diag_q_csv]).to_csv(ANALYTICS / "bridge_quarterly_diagnostics.csv", index=False)
        if model_q is not None:
            nowcast_q = nowcast_pgb_quarterly(model_q, factors_df, bridge_q_diag, target_q=_target_q)
            nowcast_q.to_parquet(ANALYTICS / "vab_nowcast.parquet")
            nowcast_q.to_csv(ANALYTICS / "vab_nowcast.csv", index=False)
            last_q = nowcast_q.iloc[-1] if not nowcast_q.empty else {}
            logger.info(
                "Quarterly bridge: R²=%.4f, R²adj=%.4f, p(β)=%.4f — "
                "latest nowcast %s: %.4f (CI=[%.3f, %.3f])",
                bridge_q_diag.get("r_squared", np.nan),
                bridge_q_diag.get("r_squared_adj", np.nan),
                bridge_q_diag.get("p_beta", np.nan),
                last_q.get("target_quarter", "?"),
                last_q.get("nowcast", np.nan),
                last_q.get("ci_low", np.nan),
                last_q.get("ci_high", np.nan),
            )
    else:
        logger.warning(
            "target_vabk_q.parquet not found — run build_modeling_dataset first. "
            "Quarterly bridge skipped."
        )


if __name__ == "__main__":
    run()
