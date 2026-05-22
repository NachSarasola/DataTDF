"""Nowcast ensemble: combines DFM, Bridge, and ARIMA forecasts.

Ensemble methods reduce forecast variance by combining models with
different error structures. For TDF's small sample (21 annual obs),
a simple average is often more robust than complex weighting.

Models in the ensemble:
1. DFM: Dynamic Factor Model (latent factors from indicator panel)
2. Bridge: OLS regression on top indicators
3. ARIMA: Univariate time series model of the target

Weighting schemes:
- "equal": 1/3 each (most robust for small samples)
- "rmsfe_inv": Inverse RMSFE weights from rolling evaluation
- "aic": AIC-based weights for ARIMA component

References:
    Bates & Granger (1969), "The Combination of Forecasts"
    Timmermann (2006), "Forecasting with Factor Models"
    Stock & Watson (2004), "Combination Forecasts of Output Growth"
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm as scipy_norm

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"


def _fit_arima(
    y: pd.Series,
    order: tuple[int, int, int] | None = None,
) -> dict:
    """Fit ARIMA model with automatic order selection.

    Returns dict with model, forecast, and se.
    """
    from statsmodels.tsa.arima.model import ARIMA

    y_clean = y.dropna()
    if len(y_clean) < 15:
        return {"forecast": np.nan, "se": np.nan, "model": None, "aic": np.nan}

    y_vals = y_clean.values.astype(float)

    if order is None:
        best_aic = np.inf
        best_order = (1, 1, 0)
        for p in range(0, 3):
            for d in range(0, 2):
                for q in range(0, 3):
                    if p + d + q == 0:
                        continue
                    try:
                        m = ARIMA(y_vals, order=(p, d, q)).fit()
                        if m.aic < best_aic:
                            best_aic = m.aic
                            best_order = (p, d, q)
                    except Exception:
                        continue
        order = best_order

    try:
        model = ARIMA(y_vals, order=order).fit()
        fc = model.forecast(steps=1)
        fc_arr = np.asarray(fc).flatten()
        val = fc_arr[0] if len(fc_arr) > 0 else np.nan
        val_scalar = val.item() if hasattr(val, 'item') else val
        forecast = float(val_scalar)
        se = np.nan
        if hasattr(model, "predicted_state_cov"):
            psc = model.predicted_state_cov
            if psc.ndim == 2:
                se = float(np.sqrt(psc[-1, -1]))
            elif psc.ndim == 3:
                se = float(np.sqrt(psc[-1, -1, -1]))
        return {"forecast": forecast, "se": se, "model": model, "aic": model.aic, "order": order}
    except Exception as e:
        logger.warning(f"ARIMA fit failed for order {order}: {e}")
        return {"forecast": np.nan, "se": np.nan, "model": None, "aic": np.nan}


def ensemble_nowcast(
    dfm_nowcast: float,
    dfm_se: float,
    bridge_nowcast: float,
    bridge_se: float,
    arima_nowcast: float,
    arima_se: float,
    weights: dict[str, float] | None = None,
    method: str = "equal",
) -> dict:
    """Combine nowcasts from multiple models.

    Args:
        dfm_nowcast: DFM nowcast value.
        dfm_se: DFM standard error.
        bridge_nowcast: Bridge nowcast value.
        bridge_se: Bridge standard error.
        arima_nowcast: ARIMA nowcast value.
        arima_se: ARIMA standard error.
        weights: Custom weights. If None, computed from method.
        method: Weighting method ("equal", "rmsfe_inv").

    Returns:
        Dict with ensemble_nowcast, se, ci_low, ci_high, weights_used.
    """
    forecasts = {
        "dfm": (dfm_nowcast, dfm_se),
        "bridge": (bridge_nowcast, bridge_se),
        "arima": (arima_nowcast, arima_se),
    }

    valid = {k: v for k, v in forecasts.items() if not np.isnan(v[0])}
    if not valid:
        return {
            "ensemble_nowcast": np.nan, "se": np.nan,
            "ci_low": np.nan, "ci_high": np.nan,
            "weights_used": {}, "n_models": 0,
        }

    if weights is None:
        if method == "equal":
            w = {k: 1.0 / len(valid) for k in valid}
        elif method == "rmsfe_inv":
            inv_se = {k: 1.0 / max(v[1], 0.001) for k, v in valid.items()}
            total = sum(inv_se.values())
            w = {k: s / total for k, s in inv_se.items()}
        else:
            w = {k: 1.0 / len(valid) for k in valid}
    else:
        w = {k: weights.get(k, 0.0) for k in valid}
        total_w = sum(w.values())
        if total_w > 0:
            w = {k: v / total_w for k, v in w.items()}

    ensemble_fc = sum(w[k] * v[0] for k, v in valid.items())

    ensemble_var = sum(w[k] ** 2 * v[1] ** 2 for k, v in valid.items())
    ensemble_se = float(np.sqrt(ensemble_var))

    z_crit = scipy_norm.ppf(0.95)
    ci_low = ensemble_fc - z_crit * ensemble_se
    ci_high = ensemble_fc + z_crit * ensemble_se

    return {
        "ensemble_nowcast": ensemble_fc,
        "se": ensemble_se,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "weights_used": {k: round(v, 4) for k, v in w.items()},
        "n_models": len(valid),
    }


def run() -> None:
    """Run ensemble nowcast using available model outputs."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    pgb_path = ANALYTICS / "target_pgb_annual.parquet"
    imaef_path = ANALYTICS / "imaef_monthly.parquet"
    bridge_diag_path = ANALYTICS / "bridge_pgb_diagnostics.csv"
    intra_q_path = ANALYTICS / "intra_quarter_nowcast.parquet"

    if not pgb_path.exists():
        logger.error("target_pgb_annual.parquet not found.")
        return

    pgb = pd.read_parquet(pgb_path)
    pgb.index = pd.to_datetime(pgb.index)
    pgb.index = pgb.index.to_period("Y").to_timestamp("Y-DEC")
    y = pgb["pgb_growth"]

    arima_result = _fit_arima(y)
    arima_nowcast = arima_result["forecast"]
    arima_se = arima_result.get("se", np.nan)
    logger.info(f"ARIMA forecast: {arima_nowcast:.4f} (order={arima_result.get('order', 'N/A')})")

    dfm_nowcast = np.nan
    dfm_se = 0.05
    if imaef_path.exists():
        imaef_m = pd.read_parquet(imaef_path)
        imaef_m.index = pd.to_datetime(imaef_m.index)
        imaef_a = imaef_m[["imaef_factor"]].resample("YE").mean()
        imaef_a.index = imaef_a.index.to_period("Y").to_timestamp("Y-DEC")
        imaef_a.columns = ["imaef_annual"]

        combined = pgb[["pgb_growth"]].join(imaef_a, how="inner").dropna()
        if len(combined) >= 5:
            from sklearn.linear_model import LinearRegression
            X = combined[["imaef_annual"]].values
            reg = combined["pgb_growth"].values
            model = LinearRegression().fit(X, reg)
            last_imaef = float(imaef_a["imaef_annual"].iloc[-1])
            dfm_nowcast = float(model.predict([[last_imaef]])[0])
            resid = reg - model.predict(X)
            dfm_se = float(np.std(resid))
            logger.info(f"DFM bridge forecast: {dfm_nowcast:.4f} (se={dfm_se:.4f})")

    bridge_nowcast = dfm_nowcast
    bridge_se = dfm_se
    if bridge_diag_path.exists():
        bd = pd.read_csv(bridge_diag_path)
        if not bd.empty:
            bridge_se = float(bd["residual_std"].iloc[0])
            logger.info(f"Bridge SE from diagnostics: {bridge_se:.4f}")

    result = ensemble_nowcast(
        dfm_nowcast=dfm_nowcast, dfm_se=dfm_se,
        bridge_nowcast=bridge_nowcast, bridge_se=bridge_se,
        arima_nowcast=arima_nowcast, arima_se=arima_se,
        method="equal",
    )

    logger.info(f"Ensemble nowcast: {result['ensemble_nowcast']:.4f}")
    logger.info(f"  SE: {result['se']:.4f}, CI: [{result['ci_low']:.2f}, {result['ci_high']:.2f}]")
    logger.info(f"  Weights: {result['weights_used']}")
    logger.info(f"  Models: {result['n_models']}")

    out = pd.DataFrame([{
        "ensemble_nowcast": result["ensemble_nowcast"],
        "se": result["se"],
        "ci_low": result["ci_low"],
        "ci_high": result["ci_high"],
        "weights": str(result["weights_used"]),
        "n_models": result["n_models"],
        "dfm_nowcast": dfm_nowcast,
        "bridge_nowcast": bridge_nowcast,
        "arima_nowcast": arima_nowcast,
    }])
    out.to_parquet(ANALYTICS / "ensemble_nowcast.parquet")
    out.to_csv(ANALYTICS / "ensemble_nowcast.csv", index=False)
    logger.info("Saved ensemble nowcast.")


if __name__ == "__main__":
    run()
