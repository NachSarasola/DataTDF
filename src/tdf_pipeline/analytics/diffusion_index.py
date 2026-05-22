"""Diffusion Index for TDF economic activity.

A diffusion index (DI) counts what fraction of indicators are expanding (value > 0)
in a given month. It requires no model, no parameter estimation, and no weights:
positive value in the already-transformed panel (log-diff / diff) means the series
is growing month-over-month.

Range: 0% (all contracting) → 100% (all expanding). 50% = neutral.

Used by ISM (PMI), Conference Board, and most major statistical offices as a
robust, model-free business-cycle signal. The DI complements the IMAEF: while
the IMAEF shows *how much* activity changed (via the DFM factor), the DI shows
*how broad* the expansion or contraction is.

Phase classification follows a simplified Conference Board methodology:
  expansion     DI_smoothed > 60%  (broad-based growth)
  slowdown      50% < DI_smoothed ≤ 60%  (growth narrowing)
  contraction   DI_smoothed ≤ 50%  (more indicators falling than rising)
  recovery      DI_smoothed rising from below 40%

Phases only change after 2 consecutive months in the new zone to filter
one-month noise.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"

BLOCKS = ["demanda_interna", "turismo", "industria_hidrocarburos"]

# Thresholds for phase classification (in %, i.e. 0-100 scale)
TH_EXPANSION = 60.0
TH_NEUTRAL = 50.0
TH_RECOVERY_FLOOR = 40.0
MIN_CONSECUTIVE = 2  # months before a phase change is confirmed


def compute_diffusion_index(
    indicators: pd.DataFrame,
    meta: pd.DataFrame,
    min_coverage_global: float = 0.50,
    min_coverage_block: float = 0.50,
) -> pd.DataFrame:
    """Compute monthly diffusion index from transformed indicator panel.

    Args:
        indicators: Wide panel (rows=months, cols=indicator labels).
            Values are already log-diff / diff — positive = expanding.
        meta: DataFrame with columns ['label', 'block']. Maps each indicator
            to its economic block.
        min_coverage_global: Fraction of all indicators that must be non-null
            for the global DI to be reported (not NaN). Months with fewer
            available indicators are flagged as 'incomplete'.
        min_coverage_block: Same threshold applied per block.

    Returns:
        DataFrame indexed by month with DI columns per block and overall,
        smoothed versions (3M MA), phase classifications, raw counts, and
        a boolean 'is_complete' column flagging months with full coverage.
    """
    label_to_block: dict[str, str] = dict(zip(meta["label"], meta["block"]))
    n_global_total = indicators.shape[1]
    block_totals: dict[str, int] = {
        blk: int((meta["block"] == blk).sum()) for blk in BLOCKS
    }

    rows: list[dict] = []
    for date, row in indicators.iterrows():
        valid = row.dropna()
        n_total = len(valid)
        if n_total == 0:
            continue

        # Global — NaN when coverage is below threshold (publication lag months)
        n_pos_global = int((valid > 0).sum())
        di_global = (
            n_pos_global / n_total * 100.0
            if n_total >= n_global_total * min_coverage_global
            else np.nan
        )

        # By block
        block_stats: dict[str, dict] = {}
        for blk in BLOCKS:
            cols_blk = [c for c in valid.index if label_to_block.get(c) == blk]
            if not cols_blk:
                block_stats[blk] = {"n_total": 0, "n_positive": 0, "di": np.nan}
                continue
            blk_vals = valid[cols_blk]
            n_blk = len(blk_vals)
            n_pos = int((blk_vals > 0).sum())
            # NaN when block coverage below proportional threshold
            di_blk = (
                n_pos / n_blk * 100.0
                if n_blk >= block_totals[blk] * min_coverage_block
                else np.nan
            )
            block_stats[blk] = {"n_total": n_blk, "n_positive": n_pos, "di": di_blk}

        rows.append({
            "date":                    pd.Timestamp(date),
            "di_global":               di_global,
            "di_demanda":              block_stats["demanda_interna"]["di"],
            "di_turismo":              block_stats["turismo"]["di"],
            "di_industria":            block_stats["industria_hidrocarburos"]["di"],
            "n_total":                 n_total,
            "n_positive":              n_pos_global,
            "n_demanda":               block_stats["demanda_interna"]["n_total"],
            "n_positive_demanda":      block_stats["demanda_interna"]["n_positive"],
            "n_turismo":               block_stats["turismo"]["n_total"],
            "n_positive_turismo":      block_stats["turismo"]["n_positive"],
            "n_industria":             block_stats["industria_hidrocarburos"]["n_total"],
            "n_positive_industria":    block_stats["industria_hidrocarburos"]["n_positive"],
            "is_complete":             not pd.isna(di_global),
        })

    df = pd.DataFrame(rows).set_index("date").sort_index()

    # 3-month trailing MA. min_periods=1 ensures recent months always get a value
    # even when the prior 1-2 months are NaN due to publication lag.
    for col in ["di_global", "di_demanda", "di_turismo", "di_industria"]:
        df[f"{col}_3m"] = df[col].rolling(window=3, center=False, min_periods=1).mean()

    # Phase classification on the smoothed global DI
    df["phase_global"]    = classify_phases(df["di_global_3m"], MIN_CONSECUTIVE)
    df["phase_demanda"]   = classify_phases(df["di_demanda_3m"], MIN_CONSECUTIVE)
    df["phase_turismo"]   = classify_phases(df["di_turismo_3m"], MIN_CONSECUTIVE)
    df["phase_industria"] = classify_phases(df["di_industria_3m"], MIN_CONSECUTIVE)

    return df


def classify_phases(
    di_series: pd.Series,
    min_consecutive: int = MIN_CONSECUTIVE,
) -> pd.Series:
    """Classify each month into an economic phase based on the smoothed DI.

    State machine with hysteresis (min_consecutive months required before
    confirming a phase change). Returns a string Series with values:
    'expansion' | 'slowdown' | 'contraction' | 'recovery'
    """
    phases = pd.Series(index=di_series.index, dtype="object")
    current_phase = "contraction"
    consecutive = 0
    pending_phase: str | None = None

    for date, value in di_series.items():
        if pd.isna(value):
            phases[date] = current_phase
            continue

        # Determine candidate phase from raw thresholds
        if value > TH_EXPANSION:
            candidate = "expansion"
        elif value > TH_NEUTRAL:
            candidate = "slowdown"
        elif value > TH_RECOVERY_FLOOR:
            # 40-50%: zona neutral. Recovery si veníamos de contracción, slowdown en cualquier otro caso.
            candidate = "recovery" if current_phase == "contraction" else "slowdown"
        else:
            candidate = "contraction"

        # Hysteresis: only switch after min_consecutive months
        if candidate != current_phase:
            if candidate == pending_phase:
                consecutive += 1
            else:
                pending_phase = candidate
                consecutive = 1

            if consecutive >= min_consecutive:
                current_phase = candidate
                pending_phase = None
                consecutive = 0
        else:
            pending_phase = None
            consecutive = 0

        phases[date] = current_phase

    return phases


def top_movers(
    indicators: pd.DataFrame,
    meta: pd.DataFrame,
    n_months: int = 1,
    top_n: int = 5,
) -> dict[str, pd.DataFrame]:
    """Return top-N expanding and contracting indicators for the latest period.

    Args:
        n_months: Average over last n_months to get recent movement.
        top_n: How many top/bottom movers to return.

    Returns:
        Dict with keys 'rising' and 'falling', each a DataFrame with
        columns ['label', 'block', 'value', 'direction'].
    """
    label_to_block = dict(zip(meta["label"], meta["block"]))
    recent = indicators.iloc[-n_months:].mean()
    recent = recent.dropna()

    df = pd.DataFrame({
        "label": recent.index,
        "value": recent.values,
        "block": [label_to_block.get(c, "unknown") for c in recent.index],
    }).sort_values("value", ascending=False)

    rising  = df[df["value"] > 0].head(top_n).assign(direction="rising")
    falling = df[df["value"] < 0].tail(top_n).sort_values("value").assign(direction="falling")

    return {"rising": rising.reset_index(drop=True), "falling": falling.reset_index(drop=True)}


def run() -> pd.DataFrame:
    """Compute diffusion index from existing analytics files and save parquet."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    ind_path  = ANALYTICS / "indicators_m.parquet"
    meta_path = ANALYTICS / "modeling_transforms.csv"

    if not ind_path.exists():
        logger.error("indicators_m.parquet not found — run build_modeling_dataset first.")
        return pd.DataFrame()
    if not meta_path.exists():
        logger.error("modeling_transforms.csv not found — run build_modeling_dataset first.")
        return pd.DataFrame()

    indicators = pd.read_parquet(ind_path)
    meta = pd.read_csv(meta_path)

    logger.info("Computing diffusion index: %d indicators, %d months", indicators.shape[1], len(indicators))

    di = compute_diffusion_index(indicators, meta)

    ANALYTICS.mkdir(parents=True, exist_ok=True)
    di.to_parquet(ANALYTICS / "diffusion_index.parquet")
    di.to_csv(ANALYTICS / "diffusion_index.csv")

    last = di.iloc[-1]
    logger.info(
        "Latest (%s): DI_global=%.1f%% (%s) | demanda=%.1f%% (%s) | "
        "turismo=%.1f%% (%s) | industria=%.1f%% (%s)",
        di.index[-1].strftime("%Y-%m"),
        last["di_global"],    last["phase_global"],
        last["di_demanda"],   last["phase_demanda"],
        last["di_turismo"],   last["phase_turismo"],
        last["di_industria"], last["phase_industria"],
    )

    return di


if __name__ == "__main__":
    run()
