"""Outlier detection and level shift correction for economic time series.

Provides robust methods to identify and handle:
1. Additive outliers (AO): single-month spikes from data errors or shocks
2. Level shifts (LS): permanent regime changes in the series mean
3. Temporary changes (TC): short-lived deviations that revert

Conservative approach: only corrects clear outliers (|z| > 5), logs the rest
for manual review. Level shifts are flagged but not removed (they carry
economic information).

References:
    Chen & Liu (1993), "Joint Estimation of Model Parameters and Outlier Effects"
    Tsay (1988), "Outliers, Level Shifts, and Variance Changes in Time Series"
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
class OutlierInfo:
    """Information about a detected outlier."""
    date: pd.Timestamp
    outlier_type: str  # "AO", "LS", "TC"
    z_score: float
    value: float
    expected: float
    corrected: bool  # whether it was auto-corrected


def _compute_robust_stats(s: pd.Series) -> tuple[float, float]:
    """Compute robust mean and std using MAD (Median Absolute Deviation)."""
    median = s.median()
    mad = (s - median).abs().median()
    if mad == 0 or np.isnan(mad):
        return float(s.mean()), float(s.std())
    robust_std = mad * 1.4826
    return float(median), float(robust_std)


def detect_additive_outliers(
    s: pd.Series,
    z_threshold: float = 5.0,
) -> list[OutlierInfo]:
    """Detect additive outliers via robust z-scores of first differences.

    Uses MAD-based robust statistics to avoid contamination from the
    outliers themselves.

    Args:
        s: Time series with DatetimeIndex.
        z_threshold: Z-score threshold for detection. Conservative default.

    Returns:
        List of detected additive outliers.
    """
    ds = s.diff().dropna()
    if len(ds) < 10:
        return []

    median, robust_std = _compute_robust_stats(ds)
    if robust_std == 0 or np.isnan(robust_std):
        return []

    z_scores = (ds - median) / robust_std
    outlier_mask = z_scores.abs() > z_threshold

    outliers = []
    for idx in z_scores[outlier_mask].index:
        outliers.append(OutlierInfo(
            date=idx,
            outlier_type="AO",
            z_score=float(z_scores.loc[idx]),
            value=float(s.loc[idx]),
            expected=float(s.loc[idx] - ds.loc[idx]),
            corrected=False,
        ))

    return outliers


def detect_level_shifts(
    s: pd.Series,
    window: int = 12,
    z_threshold: float = 4.0,
) -> list[OutlierInfo]:
    """Detect level shifts using rolling mean comparison.

    Compares rolling means before and after each point. A significant
    jump that persists indicates a level shift.

    Args:
        s: Time series.
        window: Rolling window size for mean comparison.
        z_threshold: Z-score threshold for detection.

    Returns:
        List of detected level shifts.
    """
    if len(s) < window * 3:
        return []

    rolling_mean = s.rolling(window=window, min_periods=window).mean().dropna()
    if len(rolling_mean) < window:
        return []

    ds = rolling_mean.diff().dropna()
    if ds.empty:
        return []

    median, robust_std = _compute_robust_stats(ds)
    if robust_std == 0 or np.isnan(robust_std):
        regular_std = ds.std()
        if regular_std == 0 or np.isnan(regular_std):
            return []
        robust_std = regular_std

    z_scores = (ds - median) / robust_std
    outlier_mask = z_scores.abs() > z_threshold

    outliers = []
    for idx in z_scores[outlier_mask].index:
        outliers.append(OutlierInfo(
            date=idx,
            outlier_type="LS",
            z_score=float(z_scores.loc[idx]),
            value=float(s.loc[idx]) if idx in s.index else float(rolling_mean.loc[idx]),
            expected=float(rolling_mean.loc[idx] - ds.loc[idx]) if idx in rolling_mean.index else float(s.loc[idx]),
            corrected=False,
        ))

    return outliers


def correct_additive_outliers(
    s: pd.Series,
    outliers: list[OutlierInfo],
    method: str = "linear_interp",
) -> tuple[pd.Series, list[OutlierInfo]]:
    """Correct additive outliers by interpolation.

    Level shifts are NOT corrected (they carry economic information).
    Only AO (additive outliers) are corrected.

    Args:
        s: Original series.
        outliers: List of detected outliers.
        method: Correction method. "linear_interp" or "median_replace".

    Returns:
        Corrected series and updated outlier list.
    """
    s_corrected = s.copy()
    ao_outliers = [o for o in outliers if o.outlier_type == "AO"]

    for outlier in ao_outliers:
        idx = outlier.date
        if idx not in s_corrected.index:
            continue

        if method == "linear_interp":
            neighbors = s_corrected.index[s_corrected.index < idx]
            if len(neighbors) > 0:
                prev_idx = neighbors[-1]
                neighbors_after = s_corrected.index[s_corrected.index > idx]
                if len(neighbors_after) > 0:
                    next_idx = neighbors_after[0]
                    prev_val = s_corrected.loc[prev_idx]
                    next_val = s_corrected.loc[next_idx]
                    if pd.notna(prev_val) and pd.notna(next_val):
                        s_corrected.loc[idx] = (prev_val + next_val) / 2
                        outlier.corrected = True
                        continue

        if method == "median_replace":
            window = s_corrected.loc[max(idx - pd.Timedelta(days=90), s_corrected.index[0]):
                                     min(idx + pd.Timedelta(days=90), s_corrected.index[-1])]
            median_val = window.median()
            if pd.notna(median_val):
                s_corrected.loc[idx] = median_val
                outlier.corrected = True

    return s_corrected, outliers


def process_panel(
    indicators: pd.DataFrame,
    ao_z_threshold: float = 5.0,
    ls_z_threshold: float = 4.0,
    correct_ao: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process entire indicator panel for outliers and level shifts.

    Args:
        indicators: Monthly indicator panel.
        ao_z_threshold: Z-score threshold for additive outlier detection.
        ls_z_threshold: Z-score threshold for level shift detection.
        correct_ao: Whether to auto-correct additive outliers.

    Returns:
        cleaned: Panel with AO-corrected series.
        outlier_log: DataFrame with all detected outliers.
    """
    cleaned_cols = {}
    all_outliers = []

    for col in indicators.columns:
        s = indicators[col].dropna()
        if len(s) < 20:
            cleaned_cols[col] = indicators[col]
            continue

        ao_outliers = detect_additive_outliers(s, z_threshold=ao_z_threshold)
        ls_outliers = detect_level_shifts(s, z_threshold=ls_z_threshold)
        all_outliers_for_col = ao_outliers + ls_outliers

        if correct_ao and ao_outliers:
            s_cleaned, ao_outliers = correct_additive_outliers(s, ao_outliers)
        else:
            s_cleaned = s

        cleaned_cols[col] = s_cleaned.reindex(indicators.index)

        for o in all_outliers_for_col:
            all_outliers.append({
                "indicator": col,
                "date": str(o.date),
                "type": o.outlier_type,
                "z_score": round(o.z_score, 2),
                "value": round(o.value, 4),
                "expected": round(o.expected, 4),
                "corrected": o.corrected,
            })

    cleaned = pd.DataFrame(cleaned_cols)
    outlier_log = pd.DataFrame(all_outliers)

    n_ao = sum(1 for o in all_outliers if o["type"] == "AO")
    n_ls = sum(1 for o in all_outliers if o["type"] == "LS")
    n_corrected = sum(1 for o in all_outliers if o["corrected"])

    logger.info(
        f"Outlier detection: {n_ao} AO, {n_ls} LS, {n_corrected} corrected "
        f"across {indicators.shape[1]} indicators"
    )

    return cleaned, outlier_log


def run() -> None:
    """Run outlier detection on the indicator panel."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators_path = ANALYTICS / "indicators_m.parquet"
    if not indicators_path.exists():
        logger.error("indicators_m.parquet not found. Run build_modeling_dataset first.")
        return

    indicators = pd.read_parquet(indicators_path)
    logger.info(f"Panel: {indicators.shape[1]} indicators, {indicators.shape[0]} months")

    cleaned, outlier_log = process_panel(indicators)

    cleaned.to_parquet(ANALYTICS / "indicators_m_outlier_cleaned.parquet")
    if not outlier_log.empty:
        outlier_log.to_csv(ANALYTICS / "outlier_log.csv", index=False)
        logger.info(f"Saved {len(outlier_log)} detected outliers to outlier_log.csv")

        ao_log = outlier_log[outlier_log["type"] == "AO"]
        if not ao_log.empty:
            logger.info("Top additive outliers:")
            top = ao_log.sort_values("z_score", key=abs, ascending=False).head(5)
            for _, row in top.iterrows():
                logger.info(
                    f"  {row['indicator']:<40s} | {row['date']:<12s} | "
                    f"z={row['z_score']:+.1f} | corrected={row['corrected']}"
                )
    else:
        logger.info("No outliers detected.")


if __name__ == "__main__":
    run()
