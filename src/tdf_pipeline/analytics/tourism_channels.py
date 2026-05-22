"""Tourism transmission channels for TDF.

Quantifies the lag structure between tourism indicators and downstream
economic activity (commercial sector, tax revenues, employment).

Key channels identified:
  pernoctaciones / vuelos → supermercados / IIBB → empleo_comercio
  TC real (ITCRM) → turismo receptivo (lag ~2 months)

Uses Pearson cross-correlations at lags 0-12m. p-values from t-distribution
with (n - lag - 2) degrees of freedom.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"
MANUAL    = ROOT_DIR / "data" / "manual"

# Tourism indicators that drive downstream activity
TOURISM_SOURCES = [
    "pernoctaciones_ushuaia",
    "aereo_ushuaia_desembarcados",
    "aereo_ushuaia_embarcados",
    "toh_ushuaia",
    "top_ushuaia",
]

# Downstream indicators that should respond to tourism
DOWNSTREAM_TARGETS = [
    "supermerc_ventas_total",
    "supermerc_almacen",
    "recaudacion_total",
    "empleo_comercio",
    "combustibles_ventas",
]


def _cross_corr(x: pd.Series, y: pd.Series, lag: int) -> tuple[float, float]:
    """Pearson r and p-value for y lagged `lag` months behind x (x leads y).

    Positive lag = x leads y by `lag` months.
    Returns (r, p_value). NaN when insufficient non-null overlap.
    """
    if lag >= 0:
        x_aligned = x.iloc[:len(x) - lag].values if lag > 0 else x.values
        y_aligned = y.iloc[lag:].values if lag > 0 else y.values
    else:
        # Negative lag: y leads x
        abs_lag = abs(lag)
        x_aligned = x.iloc[abs_lag:].values
        y_aligned = y.iloc[:len(y) - abs_lag].values

    # Drop NaN pairs
    mask = ~(np.isnan(x_aligned) | np.isnan(y_aligned))
    x_c = x_aligned[mask]
    y_c = y_aligned[mask]

    if len(x_c) < 10:
        return float("nan"), float("nan")

    r, p = stats.pearsonr(x_c, y_c)
    return float(r), float(p)


def compute_tourism_transmission(
    indicators: pd.DataFrame,
    lags: int = 12,
    min_abs_r: float = 0.15,
) -> pd.DataFrame:
    """Compute lagged cross-correlations: tourism sources → downstream targets.

    Args:
        indicators: Wide panel (rows=months, cols=labels), already transformed.
        lags: Maximum lag in months to test (both positive and negative).
        min_abs_r: Only return rows where |r| >= this threshold.

    Returns:
        DataFrame with columns: source, target, lag, correlation, p_value, significant.
        Sorted by |correlation| descending within each source-target pair.
    """
    rows: list[dict] = []
    lag_range = range(-lags, lags + 1)

    sources   = [c for c in TOURISM_SOURCES   if c in indicators.columns]
    targets   = [c for c in DOWNSTREAM_TARGETS if c in indicators.columns]

    for src in sources:
        for tgt in targets:
            if src == tgt:
                continue
            best_r, best_lag, best_p = 0.0, 0, 1.0
            for lag in lag_range:
                r, p = _cross_corr(indicators[src], indicators[tgt], lag)
                if pd.isna(r):
                    continue
                if abs(r) > abs(best_r):
                    best_r, best_lag, best_p = r, lag, p

            if abs(best_r) >= min_abs_r:
                rows.append({
                    "source":      src,
                    "target":      tgt,
                    "best_lag_m":  best_lag,
                    "correlation": round(best_r, 4),
                    "p_value":     round(best_p, 4),
                    "significant": best_p < 0.05,
                })

    return pd.DataFrame(rows).sort_values("correlation", key=abs, ascending=False).reset_index(drop=True)


def compute_fx_tourism_correlation(
    indicators: pd.DataFrame,
    lags: int = 12,
) -> pd.DataFrame:
    """Correlate ITCRM / TC nominal against tourism indicators at different lags.

    Reads macro_context.csv from data/manual/. Skips silently if file not found.

    Returns DataFrame with columns: fx_variable, tourism_indicator, lag, correlation, p_value.
    """
    macro_path = MANUAL / "macro_context.csv"
    if not macro_path.exists():
        logger.warning("macro_context.csv not found — run fetch_macro_context.py first.")
        return pd.DataFrame()

    macro = pd.read_csv(macro_path, parse_dates=["date"], index_col="date")
    fx_cols = [c for c in ["itcrm", "tc_nominal"] if c in macro.columns]
    if not fx_cols:
        logger.warning("macro_context.csv has no itcrm or tc_nominal columns.")
        return pd.DataFrame()

    # Align index to monthly frequency
    macro = macro.resample("MS").last()
    common_idx = indicators.index.intersection(macro.index)
    if len(common_idx) < 24:
        logger.warning("Insufficient overlap between macro context and indicators (%d months).", len(common_idx))
        return pd.DataFrame()

    ind_aligned = indicators.loc[common_idx]
    macro_aligned = macro.loc[common_idx]

    tourism_cols = [c for c in TOURISM_SOURCES if c in ind_aligned.columns]
    rows: list[dict] = []

    for fx in fx_cols:
        for tgt in tourism_cols:
            for lag in range(-lags, lags + 1):
                r, p = _cross_corr(macro_aligned[fx], ind_aligned[tgt], lag)
                if not pd.isna(r) and abs(r) >= 0.10:
                    rows.append({
                        "fx_variable":       fx,
                        "tourism_indicator": tgt,
                        "lag_m":             lag,
                        "correlation":       round(r, 4),
                        "p_value":           round(p, 4),
                        "significant":       p < 0.05,
                    })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Keep only peak lag per fx-tourism pair
    idx = df.groupby(["fx_variable", "tourism_indicator"])["correlation"].apply(
        lambda s: s.abs().idxmax()
    )
    return df.loc[idx.values].reset_index(drop=True).sort_values("correlation", key=abs, ascending=False)


def run() -> None:
    """Compute and save tourism transmission and FX-tourism correlations."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    ind_path  = ANALYTICS / "indicators_m.parquet"
    meta_path = ANALYTICS / "modeling_transforms.csv"

    if not ind_path.exists():
        logger.error("indicators_m.parquet not found — run build_modeling_dataset first.")
        return
    if not meta_path.exists():
        logger.error("modeling_transforms.csv not found.")
        return

    indicators = pd.read_parquet(ind_path)

    transmission = compute_tourism_transmission(indicators)
    fx_corr      = compute_fx_tourism_correlation(indicators)

    ANALYTICS.mkdir(parents=True, exist_ok=True)

    if not transmission.empty:
        out = ANALYTICS / "tourism_transmission.parquet"
        transmission.to_parquet(out)
        transmission.to_csv(ANALYTICS / "tourism_transmission.csv", index=False)
        logger.info("Tourism transmission saved: %d channel pairs → %s", len(transmission), out)
        logger.info("\n%s", transmission.to_string(index=False))
    else:
        logger.warning("No significant tourism transmission channels found.")

    if not fx_corr.empty:
        out_fx = ANALYTICS / "fx_tourism_correlation.parquet"
        fx_corr.to_parquet(out_fx)
        fx_corr.to_csv(ANALYTICS / "fx_tourism_correlation.csv", index=False)
        logger.info("FX-tourism correlation saved: %d pairs → %s", len(fx_corr), out_fx)
    else:
        logger.info("FX-tourism correlation skipped (no macro_context.csv or no overlap).")


if __name__ == "__main__":
    run()
