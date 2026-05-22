"""IMAEF monthly revision analysis.

Measures how much the monthly IMAEF estimate changes as new data arrives.
For each target month m, compare the estimate at vintage t (= m) with the
estimate at t + k for k in {1, 3, 6, 12} months.

Outputs:
    data/analytics/imaef_revisions_detail.csv  — one row per (target_month, lag)
    data/analytics/imaef_revisions_summary.csv — MAR and std by lag

Approach:
    Estimate DFM recursively at quarterly origins from start_year to end_year
    (re-using _build_factors_at_origin from pseudo_realtime). This is the same
    no-leakage estimation used for forecast evaluation; each origin uses only
    data up to that date.

    A "revision" is defined as:
        rev(m, k) = IMAEF(m | vintage t+k) - IMAEF(m | vintage t)
    where t is the first vintage that includes month m, and t+k adds k months
    of new data. Revision = 0 means no news; large MAR means the real-time
    estimate is unreliable.

Notes:
    - DFM factors are sign-normalised per fold; revisions can be inflation-
      invariant with respect to sign flips.  We normalise each vintage so that
      the full-sample sign convention is preserved (same as pseudo_realtime).
    - Computational cost: ~1 DFM fit per quarterly origin (≈ 44 fits for 2013-2024).
      Each fit is warm-started and capped at EM_ITER_FOLD = 200 iterations.
      Expect 30-60 min on a single CPU.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR  = Path(__file__).resolve().parents[4]
ANALYTICS = ROOT_DIR / "data" / "analytics"

# Revision lags to track (months after the target month)
REVISION_LAGS: list[int] = [1, 3, 6, 12]

# Quarterly origins: estimate DFM every 3 months
ORIGIN_FREQ: int = 3


def _load_pipeline_inputs() -> tuple[pd.DataFrame, dict[str, str]]:
    """Load break-adjusted indicators and block map from saved analytics."""
    ind_path = ANALYTICS / "indicators_m_break_adjusted.parquet"
    if not ind_path.exists():
        ind_path = ANALYTICS / "indicators_m.parquet"
    if not ind_path.exists():
        raise FileNotFoundError("indicators_m.parquet not found. Run build_modeling_dataset first.")

    indicators_adj = pd.read_parquet(ind_path)

    transforms_path = ANALYTICS / "modeling_transforms.csv"
    if not transforms_path.exists():
        raise FileNotFoundError("modeling_transforms.csv not found.")
    meta = pd.read_csv(transforms_path)
    label_to_block = dict(zip(meta["label"], meta["block"]))

    return indicators_adj, label_to_block


def _normalise_sign_convention(
    imaef_series: pd.Series,
    reference: pd.Series,
) -> pd.Series:
    """Flip sign if the vintage IMAEF anti-correlates with the reference.

    The Kalman smoother can flip factor signs between folds. We align each
    vintage to the full-sample IMAEF so revisions capture data uncertainty,
    not sign-flip artifacts.
    """
    if imaef_series.dropna().empty or reference.dropna().empty:
        return imaef_series
    common = imaef_series.index.intersection(reference.index)
    if len(common) < 3:
        return imaef_series
    corr = float(imaef_series.loc[common].corr(reference.loc[common]))
    if corr < 0:
        return -imaef_series
    return imaef_series


def build_revision_table(
    indicators_adj: pd.DataFrame,
    label_to_block: dict[str, str],
    start_year: int = 2013,
    end_year:   int = 2023,
    lags: list[int] = REVISION_LAGS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate IMAEF at quarterly origins and compute revisions.

    For each quarterly origin, estimate DFM → extract IMAEF series.
    Then for each target month m covered by ≥2 vintages, compute:
        rev(m, k) = imaef(m | vintage t+k) - imaef(m | vintage t)
    where t is the first vintage that included month m.

    Returns:
        detail: DataFrame with columns
            [target_month, vintage_date, vintage_lag_months, imaef_vintage, imaef_initial, revision]
        summary: MAR, std, n_obs, bias by lag
    """
    from tdf_pipeline.evaluation.pseudo_realtime import _build_factors_at_origin

    # Build list of quarterly origins
    all_origins = pd.date_range(
        f"{start_year}-03-01", f"{end_year}-12-01", freq=f"{ORIGIN_FREQ}MS"
    )
    logger.info(f"Revision analysis: {len(all_origins)} origins, lags={lags}")

    # --- Estimate IMAEF at each origin ---
    vintage_map: dict[pd.Timestamp, pd.Series] = {}

    for origin in all_origins:
        logger.info(f"  Fitting DFM at origin {origin.strftime('%Y-%m')} ...")
        try:
            factors_df = _build_factors_at_origin(
                indicators_adj,
                label_to_block,
                end_date=origin,
            )
            if factors_df is None or "imaef_factor" not in factors_df.columns:
                logger.warning(f"  No IMAEF at {origin.strftime('%Y-%m')}, skipping")
                continue
            vintage_map[origin] = factors_df["imaef_factor"].copy()
        except Exception as exc:
            logger.warning(f"  DFM failed at {origin.strftime('%Y-%m')}: {exc}")
            continue

    if len(vintage_map) < 2:
        logger.error("Not enough successful vintage estimates for revision analysis.")
        return pd.DataFrame(), pd.DataFrame()

    # --- Align sign conventions to the latest (most-data) vintage ---
    reference_vintage = vintage_map[max(vintage_map.keys())]
    vintage_map = {
        k: _normalise_sign_convention(v, reference_vintage)
        for k, v in vintage_map.items()
    }

    origins_sorted = sorted(vintage_map.keys())

    # --- Compute revisions ---
    detail_rows: list[dict] = []

    for i, origin_t0 in enumerate(origins_sorted):
        imaef_t0 = vintage_map[origin_t0]
        # Months covered by this vintage (up to the origin date)
        covered_months = imaef_t0.dropna().index[imaef_t0.dropna().index <= origin_t0]

        for lag in lags:
            # Find the vintage that is approximately lag months later
            target_vintage = origin_t0 + pd.DateOffset(months=lag)
            target_vintage = target_vintage.to_period("M").to_timestamp("MS")
            # Find the closest available vintage
            later_origins = [o for o in origins_sorted if o >= target_vintage]
            if not later_origins:
                continue
            origin_tk = min(later_origins, key=lambda o: abs(o - target_vintage))
            imaef_tk = vintage_map[origin_tk]

            # Actual lag in months between the two vintages
            actual_lag = int(
                (origin_tk.to_period("M") - origin_t0.to_period("M")).n
            )

            for month in covered_months:
                if month not in imaef_tk.index:
                    continue
                val_t0 = imaef_t0.loc[month]
                val_tk = imaef_tk.loc[month]
                if pd.isna(val_t0) or pd.isna(val_tk):
                    continue
                detail_rows.append({
                    "target_month":      month,
                    "vintage_initial":   origin_t0,
                    "vintage_revised":   origin_tk,
                    "vintage_lag_months": actual_lag,
                    "imaef_initial":     float(val_t0),
                    "imaef_revised":     float(val_tk),
                    "revision":          float(val_tk - val_t0),
                    "abs_revision":      float(abs(val_tk - val_t0)),
                })

    if not detail_rows:
        return pd.DataFrame(), pd.DataFrame()

    detail = pd.DataFrame(detail_rows).sort_values(["target_month", "vintage_lag_months"])

    # --- Summary by lag ---
    summary_rows: list[dict] = []
    for lag, grp in detail.groupby("vintage_lag_months"):
        summary_rows.append({
            "vintage_lag_months": lag,
            "n_obs":   len(grp),
            "mar":     float(grp["abs_revision"].mean()),   # Mean Absolute Revision
            "std":     float(grp["revision"].std()),
            "bias":    float(grp["revision"].mean()),       # systematic over/under-revision
            "pct_90":  float(grp["abs_revision"].quantile(0.90)),
        })
    summary = pd.DataFrame(summary_rows).sort_values("vintage_lag_months")

    return detail, summary


def run(
    start_year: int = 2013,
    end_year:   int = 2023,
) -> None:
    """Run IMAEF revision analysis and save outputs."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators_adj, label_to_block = _load_pipeline_inputs()
    logger.info(
        f"Revision analysis: {indicators_adj.shape[1]} indicators, "
        f"{start_year}–{end_year}"
    )

    detail, summary = build_revision_table(
        indicators_adj, label_to_block,
        start_year=start_year, end_year=end_year,
    )

    if detail.empty:
        logger.error("Revision analysis produced no rows.")
        return

    detail.to_csv(ANALYTICS / "imaef_revisions_detail.csv", index=False)
    summary.to_csv(ANALYTICS / "imaef_revisions_summary.csv", index=False)
    logger.info(f"Saved {len(detail)} revision records and summary.")

    logger.info("Revision summary (MAR = Mean Absolute Revision):")
    for _, row in summary.iterrows():
        logger.info(
            f"  lag={row['vintage_lag_months']:>3} months | "
            f"MAR={row['mar']:.4f} | bias={row['bias']:+.4f} | "
            f"90th pct={row['pct_90']:.4f} | n={int(row['n_obs'])}"
        )


if __name__ == "__main__":
    run()
