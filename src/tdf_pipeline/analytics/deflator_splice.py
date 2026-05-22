"""Spliced deflator for public spending: Construction (F) 2004-2022 + IPC Patagonia 2023-2026.

Methodology:
- 2004-2022: PGB implicit deflator for Construction sector (F) from 13_1_15.
  This captures price changes in construction costs (materials, labor) which
  are a major component of provincial government spending.
  Avoids endogeneity: excludes government sectors (L, M, N) from the deflator.
- 2023-2026: IPC Patagonia, rebased to 2004=100 and level-adjusted at 2022
  splice point to avoid artificial jumps.

Rationale:
- IPC Patagonia overstates TdF inflation for government purchases (+68pp in 2023)
- PGB total deflator is endogenous (includes govt sectors)
- Construction deflator is the best proxy: exogenous, TdF-relevant, available

Splice formula:
    splice_factor = defl_construccion[2022] / ipc_rebased[2022]
    ipc_spliced[y] = ipc_rebased[y] * splice_factor  for y >= 2023

Output: data/analytics/deflator_spliced.parquet
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
STAGED = ROOT / "data" / "staged"
ANALYTICS = ROOT / "data" / "analytics"

SPLICE_YEAR = 2022

IPC_PATAGONIA_DEC = {
    2016: 100.0, 2017: 123.4627, 2018: 185.9051, 2019: 286.3760,
    2020: 378.8585, 2021: 574.5000, 2022: 1115.9000, 2023: 3433.8000,
    2024: 7717.1000, 2025: 10258.6285, 2026: 11378.0000,
}

IPC_BASE_YEAR = 2004
IPC_BASE_VALUE = 7.92


def load_construction_deflator() -> pd.Series:
    """Load PGB implicit deflator for Construction (sector F) from staged data."""
    df = pd.read_parquet(STAGED / "ipiec_targeted_series.parquet")
    sub = df[df["series_name"] == "deflactor_pgb_sector_F_construccion"]
    if sub.empty:
        raise ValueError("deflactor_pgb_sector_F_construccion not found in staged data")
    s = sub[["date", "value"]].drop_duplicates("date").set_index("date")["value"]
    s.index = pd.to_datetime(s.index)
    s.index = s.index.to_period("Y").to_timestamp("Y-DEC")
    return s.sort_index()


def _ipc_annual_dec() -> pd.Series:
    """IPC Patagonia December values (base Dec 2016=100)."""
    rows = []
    for y, val in IPC_PATAGONIA_DEC.items():
        rows.append({"date": pd.Timestamp(year=y, month=12, day=1), "ipc": val})
    df = pd.DataFrame(rows)
    s = df.set_index("date")["ipc"]
    s.index = pd.to_datetime(s.index)
    return s


def _rebase_ipc_to_2004(ipc_dec: pd.Series) -> pd.Series:
    """Rebase IPC from base Dec 2016=100 to base 2004=100."""
    scale = 100.0 / IPC_BASE_VALUE
    return ipc_dec * scale


def build_spliced_deflator() -> pd.DataFrame:
    """Build spliced annual deflator: Construction (F) 2004-2022 + IPC 2023-2026.

    Returns DataFrame with columns:
        date: December of each year
        deflator_construction: PGB implicit deflator for Construction (2004-2024)
        ipc_rebased: IPC Patagonia rebased to 2004=100 (2016-2026)
        deflator_spliced: combined series (2004-2026)
        source: "construction" or "ipc_spliced"
    """
    defl_const = load_construction_deflator()
    ipc_dec = _ipc_annual_dec()
    ipc_rebased = _rebase_ipc_to_2004(ipc_dec)

    all_years = sorted(set(defl_const.index.year) | set(ipc_rebased.index.year))

    rows = []
    for y in all_years:
        date = pd.Timestamp(year=y, month=12, day=1)
        dc_mask = defl_const.index.year == y
        dc = defl_const[dc_mask].values[0] if dc_mask.any() else None
        ir_mask = ipc_rebased.index.year == y
        ir = ipc_rebased[ir_mask].values[0] if ir_mask.any() else None

        if y <= SPLICE_YEAR:
            spliced = dc
            source = "construction"
        else:
            if dc is not None and ir is not None:
                splice_factor = dc / ir
            else:
                dc_2022 = defl_const[defl_const.index.year == SPLICE_YEAR].values[0]
                ir_2022 = ipc_rebased[ipc_rebased.index.year == SPLICE_YEAR].values[0]
                splice_factor = dc_2022 / ir_2022
            spliced = ir * splice_factor
            source = "ipc_spliced"

        rows.append({
            "date": date,
            "deflator_construction": dc,
            "ipc_rebased": ir,
            "deflator_spliced": spliced,
            "source": source,
        })

    result = pd.DataFrame(rows)
    result.to_parquet(ANALYTICS / "deflator_spliced.parquet", index=False)

    logger.info(f"Spliced deflator saved: {len(result)} annual observations")
    logger.info(f"  Range: {result['date'].min()} to {result['date'].max()}")
    logger.info(f"  Construction: {result['deflator_construction'].notna().sum()} years")
    logger.info(f"  IPC spliced:  {result['source'].eq('ipc_spliced').sum()} years")

    return result


def run_diagnostics(defl_df: pd.DataFrame) -> pd.DataFrame:
    """Generate diagnostics table comparing inflation rates."""
    diag_rows = []
    dates = pd.to_datetime(defl_df["date"])
    for i, row in defl_df.iterrows():
        y = dates.iloc[i].year
        if y <= 2004:
            continue
        prev_mask = dates.dt.year == y - 1
        if not prev_mask.any():
            continue
        prev = defl_df[prev_mask].iloc[0]

        infl_const = None
        infl_ipc = None
        infl_spliced = None

        if row["deflator_construction"] and prev["deflator_construction"]:
            infl_const = (row["deflator_construction"] / prev["deflator_construction"] - 1) * 100
        if row["ipc_rebased"] and prev["ipc_rebased"]:
            infl_ipc = (row["ipc_rebased"] / prev["ipc_rebased"] - 1) * 100
        if row["deflator_spliced"] and prev["deflator_spliced"]:
            infl_spliced = (row["deflator_spliced"] / prev["deflator_spliced"] - 1) * 100

        diag_rows.append({
            "year": y,
            "inflation_construction": infl_const,
            "inflation_ipc_rebased": infl_ipc,
            "inflation_spliced": infl_spliced,
            "source": row["source"],
            "splice_jump_pp": (infl_spliced - infl_const) if infl_spliced and infl_const else None,
        })

    diag = pd.DataFrame(diag_rows)
    diag.to_csv(ANALYTICS / "deflator_splice_diagnostics.csv", index=False)

    logger.info("Diagnostics saved: deflator_splice_diagnostics.csv")
    for _, r in diag.iterrows():
        logger.info(
            f"  {int(r['year'])}: const={r['inflation_construction']:.1f}% "
            f"ipc={r['inflation_ipc_rebased']:.1f}% "
            f"spliced={r['inflation_spliced']:.1f}% "
            f"[{r['source']}]"
        )

    return diag


def run() -> None:
    """Build spliced deflator and run diagnostics."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    defl_df = build_spliced_deflator()
    run_diagnostics(defl_df)


if __name__ == "__main__":
    run()
