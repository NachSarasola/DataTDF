"""Structural break detection and adjustment for DFM indicators.

Argentina's economy has experienced multiple structural breaks that violate
the DFM assumption of time-invariant parameters. This module:

1. Defines known break dates (COVID, exchange crises, policy shifts)
2. Creates dummy variables (level shifts + pulse outliers)
3. Pre-adjusts indicator series by regressing out break effects
4. Returns residuals for clean DFM estimation

The pre-adjustment approach is used because statsmodels' DynamicFactorMQ
does not support exogenous regressors with structural breaks natively.

References:
    Stock & Watson (2002), "Macroeconomic Forecasting Using Diffusion Indexes"
    Bai & Ng (2002), "Determining the Number of Factors in Approximate Factor Models"
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"


@dataclass
class BreakDate:
    """Known structural break with type and description."""
    date: str
    break_type: str  # "level_shift" or "pulse"
    description: str


KNOWN_BREAKS_LEGACY: list[BreakDate] = [
    # All are real economic events, not measurement artifacts.
    # Kept for regime analysis / historical reference only — do NOT feed to
    # adjust_series_for_breaks: removing real contractions from an activity
    # index desyncs it from the annual PGB target that does show them.
    BreakDate("2018-09-01", "level_shift", "Crisis cambiaria Argentina"),
    BreakDate("2020-03-01", "level_shift", "COVID lockdown"),
    BreakDate("2020-05-01", "pulse", "COVID deepest trough"),
    BreakDate("2023-12-01", "level_shift", "Cambio de regimen economico"),
    BreakDate("2024-04-01", "pulse", "Ajuste tarifario masivo"),
]

# Activity index must show real economic contractions (plan B4).
# Auto-detection (z > 7.0) still catches genuine data / measurement errors.
KNOWN_BREAKS: list[BreakDate] = []


def create_break_dummies(
    index: pd.DatetimeIndex,
    breaks: list[BreakDate] | None = None,
) -> pd.DataFrame:
    """Create dummy matrix for structural breaks.

    For level_shift breaks: dummy = 1 from break date onward.
    For pulse breaks: dummy = 1 only in the break month.

    Returns DataFrame with one column per break.
    """
    if breaks is None:
        breaks = KNOWN_BREAKS

    dummies = {}
    for brk in breaks:
        brk_ts = pd.Timestamp(brk.date)
        col_name = f"break_{brk.date[:7]}_{brk.break_type}"
        if brk.break_type == "level_shift":
            dummies[col_name] = (index >= brk_ts).astype(float)
        elif brk.break_type == "pulse":
            dummies[col_name] = (index == brk_ts).astype(float)
    return pd.DataFrame(dummies, index=index)


def _auto_detect_outliers(
    s: pd.Series,
    z_threshold: float = 4.0,
) -> list[pd.Timestamp]:
    """Detect additive outliers via z-score of first differences.

    Conservative: only flags |z| > z_threshold to avoid false positives
    in volatile macro series.
    """
    ds = s.diff().dropna()
    mu, sigma = ds.mean(), ds.std()
    if sigma == 0 or np.isnan(sigma):
        return []
    z_scores = (ds - mu) / sigma
    outlier_dates = z_scores[z_scores.abs() > z_threshold].index
    return list(outlier_dates)


def adjust_series_for_breaks(
    indicators: pd.DataFrame,
    breaks: list[BreakDate] | None = None,
    auto_detect: bool = True,
    z_threshold: float = 7.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pre-adjust indicator panel for structural breaks.

    For each indicator:
    1. Regress on break dummies (known + auto-detected pulses)
    2. Return residuals (break-free series)

    Args:
        indicators: Monthly indicator panel (DatetimeIndex x columns).
        breaks: List of known break dates. Uses KNOWN_BREAKS if None.
        auto_detect: Whether to auto-detect additive outliers.
        z_threshold: Z-score threshold for auto-detection.

    Returns:
        adjusted: Residuals from break regression (clean series for DFM).
        break_info: DataFrame with detected breaks per indicator.
    """
    if breaks is None:
        breaks = KNOWN_BREAKS

    idx = indicators.index
    known_dummies = create_break_dummies(idx, breaks)

    adjusted_cols = {}
    break_rows = []

    for col in indicators.columns:
        s = indicators[col].dropna()
        if len(s) < 20:
            adjusted_cols[col] = indicators[col]
            continue

        # Build design matrix: known dummies + auto-detected pulses
        dummies = known_dummies.copy()

        if auto_detect:
            auto_outliers = _auto_detect_outliers(s, z_threshold=z_threshold)
            for ot in auto_outliers:
                pulse_col = f"auto_pulse_{ot.strftime('%Y-%m')}"
                dummies[pulse_col] = (idx == ot).astype(float)

        # Align and regress
        common_idx = s.index.intersection(dummies.index)
        if len(common_idx) < 20:
            adjusted_cols[col] = indicators[col]
            continue

        y = s.loc[common_idx]
        X = dummies.loc[common_idx]

        # Drop columns that are all zeros after alignment
        X = X.loc[:, (X != 0).any()]

        if X.empty or X.shape[1] == 0:
            adjusted_cols[col] = indicators[col]
            continue

        # OLS: y = X * beta + residual
        X_with_const = pd.concat([pd.Series(1.0, index=X.index, name="const"), X], axis=1)
        try:
            beta, residuals, _, _ = np.linalg.lstsq(X_with_const.values, y.values, rcond=None)
            residual_series = pd.Series(residuals, index=common_idx, name=col)
            adjusted_cols[col] = residual_series.reindex(indicators.index)

            # Log significant breaks
            for i, brk_col in enumerate(X.columns):
                if abs(beta[i + 1]) > 0.5 * s.std():  # economically significant
                    break_rows.append({
                        "indicator": col,
                        "break_date": brk_col,
                        "beta": float(beta[i + 1]),
                        "series_std": float(s.std()),
                    })
        except Exception:
            adjusted_cols[col] = indicators[col]

    adjusted = pd.DataFrame(adjusted_cols)
    break_info = pd.DataFrame(break_rows)

    logger.info(
        f"Break adjustment: {len(break_rows)} significant breaks detected "
        f"across {indicators.shape[1]} indicators"
    )
    return adjusted, break_info


def estimate_regime_specific_loadings(
    indicators: pd.DataFrame,
    breaks: list[BreakDate] | None = None,
    min_obs: int = 24,
) -> pd.DataFrame:
    """Estimate DFM loadings separately for each regime (diagnostic).

    Splits the sample at each level_shift break and estimates a simple
    PCA-based factor model per regime. Compares loadings to assess stability.

    Returns DataFrame with regime-specific loadings for comparison.
    """
    if breaks is None:
        breaks = KNOWN_BREAKS

    level_shifts = sorted(
        [b.date for b in breaks if b.break_type == "level_shift"]
    )
    level_shifts = [pd.Timestamp(d) for d in level_shifts]

    # Define regime boundaries
    boundaries = [indicators.index.min()] + level_shifts + [indicators.index.max()]
    regimes = []
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        mask = (indicators.index >= start) & (indicators.index <= end)
        regime_data = indicators[mask]
        if len(regime_data) >= min_obs:
            regimes.append({
                "name": f"{start.strftime('%Y-%m')} to {end.strftime('%Y-%m')}",
                "data": regime_data,
            })

    if len(regimes) < 2:
        logger.warning("Not enough data for regime-specific analysis.")
        return pd.DataFrame()

    # PCA per regime
    all_loadings = []
    for regime in regimes:
        data = regime["data"].copy()
        # Fill NaN with column mean, then fill remaining with 0
        col_means = data.mean()
        data = data.fillna(col_means).fillna(0)
        if data.empty:
            continue
        data_std = (data - data.mean()) / data.std().replace(0, 1).replace(np.nan, 1)
        n_factors = min(3, data_std.shape[1])
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_factors)
        pca.fit(data_std)
        for f_idx in range(n_factors):
            for col in data.columns:
                all_loadings.append({
                    "regime": regime["name"],
                    "factor": f_idx,
                    "indicator": col,
                    "loading": float(pca.components_[f_idx, data.columns.get_loc(col)]),
                })

    return pd.DataFrame(all_loadings)


def run() -> None:
    """Run structural break analysis on the indicator panel."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators_path = ANALYTICS / "indicators_m.parquet"
    if not indicators_path.exists():
        logger.error("indicators_m.parquet not found. Run build_modeling_dataset first.")
        return

    indicators = pd.read_parquet(indicators_path)
    logger.info(f"Panel: {indicators.shape[1]} indicators, {indicators.shape[0]} months")

    # 1. Adjust for breaks
    adjusted, break_info = adjust_series_for_breaks(indicators)
    adjusted.to_parquet(ANALYTICS / "indicators_m_break_adjusted.parquet")
    break_info.to_csv(ANALYTICS / "structural_breaks_detected.csv", index=False)
    logger.info(f"Saved break-adjusted indicators and {len(break_info)} detected breaks")

    # 2. Regime-specific loadings
    regime_loadings = estimate_regime_specific_loadings(indicators)
    if not regime_loadings.empty:
        regime_loadings.to_csv(ANALYTICS / "dfm_loadings_by_regime.csv", index=False)
        logger.info(f"Saved regime-specific loadings: {regime_loadings['regime'].nunique()} regimes")

    # 3. Summary
    if not break_info.empty:
        logger.info("Top structural breaks:")
        top = break_info.sort_values("beta", key=abs, ascending=False).head(5)
        for _, row in top.iterrows():
            logger.info(f"  {row['indicator']:<40s} | {row['break_date']:<20s} | beta={row['beta']:+.3f}")


if __name__ == "__main__":
    run()
