"""Intra-quarter nowcast with ragged edge handling.

Produces a nowcast that updates each time a new monthly data point arrives
within the current quarter, following the approach of the NY Fed Nowcasting Model
and ECB nowcasting framework.

Methodology:
1. Re-estimate DFM with data available up to the latest month
2. Extract smoothed factors for observed months
3. Project factors for missing months using AR(1) dynamics
4. Aggregate observed + projected factors to quarterly average
5. Map quarterly factor to VAB growth via bridge equation

Output:
    data/analytics/intra_quarter_nowcast.parquet
    Columns: quarter, vintage_month, nowcast, ci_low, ci_high,
             months_observed, months_projected, factor_q

References:
    Giannone, Reichlin & Small (2008), "Nowcasting: The Real-Time Informational
    Content of Macroeconomic Data Releases"
    Bańbura & Modugno (2014), "Maximum Likelihood Estimation of Factor Models"
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm as scipy_norm

from tdf_pipeline.models.dfm_mixed_freq import (
    fit_dfm_blocks,
    _load_blocks,
    FACTOR_BLOCKS,
)

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"


def _get_quarter_months(quarter: pd.Period) -> list[pd.Period]:
    """Return the 3 monthly periods within a quarter."""
    start = quarter.start_time
    return [
        pd.Period(start, freq="M"),
        pd.Period(start + pd.offsets.MonthBegin(1), freq="M"),
        pd.Period(start + pd.offsets.MonthBegin(2), freq="M"),
    ]


def _project_factor_ar1(
    factor_series: pd.Series,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project factor forward using AR(1) dynamics.

    Returns (projected_values, projected_se) for each step.
    """
    if len(factor_series) < 10:
        return np.full(n_steps, np.nan), np.full(n_steps, np.nan)

    y = factor_series.dropna().values
    y_lag = y[:-1]
    y_curr = y[1:]

    beta = np.cov(y_lag, y_curr)[0, 1] / np.var(y_lag) if np.var(y_lag) > 0 else 0.0
    alpha = y_curr.mean() - beta * y_lag.mean()
    resid_std = np.std(y_curr - (alpha + beta * y_lag))

    last_val = y[-1]
    projections = []
    se_values = []
    for h in range(1, n_steps + 1):
        proj = alpha + beta * last_val
        se = resid_std * np.sqrt((1 - beta ** (2 * h)) / (1 - beta ** 2)) if abs(beta) < 1 else resid_std * np.sqrt(h)
        projections.append(proj)
        se_values.append(se)
        last_val = proj

    return np.array(projections), np.array(se_values)


def nowcast_intra_quarter(
    indicators: pd.DataFrame,
    target_q: pd.DataFrame,
    bridge_reg,
    bridge_residual_std: float,
    current_quarter: pd.Period | None = None,
    label_to_block: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Produce intra-quarter nowcast with ragged edge handling.

    For each month within the current quarter that has data:
    1. Fit DFM up to that month
    2. Extract smoothed factors
    3. Project missing months via AR(1)
    4. Aggregate to quarterly factor
    5. Map to VAB growth via bridge

    Args:
        indicators: Monthly indicator panel.
        target_q: Quarterly VAB target (for backward compat, not used in state space).
        bridge_reg: Fitted bridge regression (LinearRegression).
        bridge_residual_std: Residual std from bridge regression.
        current_quarter: Target quarter. Defaults to current quarter.
        label_to_block: Mapping from indicator label to block.

    Returns:
        DataFrame with columns: quarter, vintage_month, nowcast,
        ci_low, ci_high, months_observed, months_projected, factor_q.
    """
    if current_quarter is None:
        current_quarter = pd.Period(pd.Timestamp.today(), freq="Q")

    if label_to_block is None:
        meta_path = ANALYTICS / "modeling_transforms.csv"
        if meta_path.exists():
            label_to_block = _load_blocks(meta_path)
        else:
            label_to_block = {}

    quarter_months = _get_quarter_months(current_quarter)
    indicators.index = pd.to_datetime(indicators.index)

    rows = []

    for vintage_idx, month_period in enumerate(quarter_months):
        month_ts = month_period.to_timestamp("M")
        cutoff = indicators[indicators.index <= month_ts]

        if cutoff.empty or cutoff.index.max().to_period("M") < quarter_months[0]:
            continue

        try:
            result, _ = fit_dfm_blocks(
                cutoff, target_q, label_to_block,
                factor_order=1, em_iter=300,
                adjust_for_breaks=False,
            )
        except Exception as e:
            logger.warning(f"DFM fit failed for vintage {month_period}: {e}")
            continue

        smoothed = result.states.smoothed
        factor_cols = [c for c in smoothed.columns if c in FACTOR_BLOCKS]
        if not factor_cols:
            factor_cols = list(smoothed.columns[:3])

        idx = pd.PeriodIndex(smoothed.index, freq="M").to_timestamp("M")
        factors = pd.DataFrame(
            {c: smoothed[c].values for c in factor_cols}, index=idx
        )

        factors.index = pd.to_datetime(factors.index)

        months_observed = 0
        months_projected = 0
        factor_values = []

        for qm in quarter_months:
            qm_ts = qm.to_timestamp("M")
            if qm_ts in factors.index and factors.loc[qm_ts].notna().any():
                factor_val = factors.loc[qm_ts][factor_cols].mean()
                factor_values.append(factor_val)
                months_observed += 1
            else:
                factor_values.append(np.nan)
                months_projected += 1

        factor_arr = np.array(factor_values)
        observed_mask = ~np.isnan(factor_arr)

        if observed_mask.sum() == 0:
            # No months observed in quarter: project all 3 from factor history
            factor_series = factors[factor_cols[0]].dropna() if factor_cols else pd.Series()
            if len(factor_series) < 10:
                continue
            proj, _ = _project_factor_ar1(factor_series, 3)
            factor_arr = proj
            months_observed = 0
            months_projected = 3
            observed_mask = np.array([True, True, True])
        elif observed_mask.sum() < 3:
            last_observed = factor_arr[observed_mask][-1]
            n_missing = (~observed_mask).sum()
            if n_missing > 0:
                factor_series = factors[factor_cols[0]].dropna() if factor_cols else pd.Series()
                if len(factor_series) >= 10:
                    proj, _ = _project_factor_ar1(factor_series, int(n_missing))
                    factor_arr[~observed_mask] = proj
                else:
                    factor_arr[~observed_mask] = last_observed

        factor_q = float(np.nanmean(factor_arr))

        if bridge_reg is not None:
            nowcast = float(bridge_reg.predict([[factor_q]])[0])
            se_total = np.sqrt(bridge_residual_std ** 2 + 0.01 * months_projected)
            z_crit = scipy_norm.ppf(0.95)
            ci_low = nowcast - z_crit * se_total
            ci_high = nowcast + z_crit * se_total
        else:
            nowcast = np.nan
            ci_low = np.nan
            ci_high = np.nan

        rows.append({
            "quarter": str(current_quarter),
            "vintage_month": str(month_period),
            "nowcast": nowcast,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "months_observed": months_observed,
            "months_projected": months_projected,
            "factor_q": factor_q,
        })

    return pd.DataFrame(rows)


def run() -> None:
    """Run intra-quarter nowcast for the current quarter."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators_path = ANALYTICS / "indicators_m.parquet"
    bridge_path = ANALYTICS / "bridge_pgb_diagnostics.csv"
    pgb_path = ANALYTICS / "target_pgb_annual.parquet"

    if not indicators_path.exists():
        logger.error("indicators_m.parquet not found. Run build_modeling_dataset first.")
        return

    indicators = pd.read_parquet(indicators_path)
    label_to_block = _load_blocks(ANALYTICS / "modeling_transforms.csv")

    bridge_reg = None
    bridge_residual_std = 0.05

    if bridge_path.exists():
        bridge_diag = pd.read_csv(bridge_path)
        if not bridge_diag.empty:
            bridge_residual_std = float(bridge_diag["residual_std"].iloc[0])
            logger.info(f"Bridge residual std: {bridge_residual_std:.4f}")

    if pgb_path.exists():
        from sklearn.linear_model import LinearRegression
        pgb = pd.read_parquet(pgb_path)
        pgb.index = pd.to_datetime(pgb.index)
        pgb.index = pgb.index.to_period("Y").to_timestamp("Y-DEC")

        imaef_path = ANALYTICS / "imaef_monthly.parquet"
        if imaef_path.exists():
            imaef_m = pd.read_parquet(imaef_path)
            imaef_m.index = pd.to_datetime(imaef_m.index)
            imaef_a = imaef_m[["imaef_factor"]].resample("YE").mean()
            imaef_a.index = imaef_a.index.to_period("Y").to_timestamp("Y-DEC")
            imaef_a.columns = ["imaef_annual"]

            combined = pgb[["pgb_growth"]].join(imaef_a, how="inner").dropna()
            if len(combined) >= 5:
                X = combined[["imaef_annual"]].values
                y = combined["pgb_growth"].values
                bridge_reg = LinearRegression().fit(X, y)
                logger.info(f"Bridge fitted: R²={bridge_reg.score(X, y):.4f}")

    current_quarter = pd.Period(pd.Timestamp.today(), freq="Q")
    logger.info(f"Intra-quarter nowcast for {current_quarter}")

    target_q_path = ANALYTICS / "target_vabk_q.parquet"
    target_q = pd.read_parquet(target_q_path) if target_q_path.exists() else pd.DataFrame()

    result_df = nowcast_intra_quarter(
        indicators, target_q, bridge_reg, bridge_residual_std,
        current_quarter, label_to_block,
    )

    if not result_df.empty:
        result_df.to_parquet(ANALYTICS / "intra_quarter_nowcast.parquet")
        result_df.to_csv(ANALYTICS / "intra_quarter_nowcast.csv", index=False)
        logger.info(f"Saved intra-quarter nowcast: {len(result_df)} vintages")
        for _, row in result_df.iterrows():
            logger.info(
                f"  {row['vintage_month']}: nowcast={row['nowcast']:.2f}% "
                f"({row['months_observed']} obs, {row['months_projected']} proj)"
            )
    else:
        logger.warning("No intra-quarter nowcast produced.")


if __name__ == "__main__":
    run()
