from __future__ import annotations

import re
import numpy as np
import pandas as pd

from tdf_pipeline.config import PGB_BASELINE_END, PGB_BASELINE_START


def _pick_best_series(df: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    mask = np.zeros(len(df), dtype=bool)
    for kw in keywords:
        mask |= df["canonical_series_name"].str.contains(kw, na=False)
    subset = df[mask].copy()
    if subset.empty:
        return subset
    counts = subset.groupby("series_uid")["date"].count().sort_values(ascending=False)
    best_uid = counts.index[0]
    return subset[subset["series_uid"] == best_uid].copy()


def build_pgb_validation_tables(panel_dedup: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = panel_dedup.copy()
    if df.empty:
        return {
            "pgb_annual_validation": pd.DataFrame(),
            "pgb_sector_contrib": pd.DataFrame(),
            "pgb_bridge_candidates": pd.DataFrame(),
        }

    df["year"] = pd.to_datetime(df["date"]).dt.year
    baseline_mask = (df["date"] >= pd.Timestamp(PGB_BASELINE_START)) & (df["date"] <= pd.Timestamp(PGB_BASELINE_END))

    local = df[(df["source_family"] == "modelo_cierre_local") & (df["freq"] == "A") & baseline_mask].copy()
    ipiec = df[
        (df["source_family"] == "ipiec_portal")
        & (df["source_dataset"].astype(str).str.startswith("13_1_"))
        & (df["freq"] == "A")
        & baseline_mask
    ].copy()

    local_total = _pick_best_series(local, ["valor agregado", "producto geografico bruto"])
    ipiec_total = _pick_best_series(ipiec, ["producto geografico bruto", "total"])
    if local_total.empty or ipiec_total.empty:
        annual_validation = pd.DataFrame()
    else:
        annual_validation = (
            local_total[["year", "value"]]
            .rename(columns={"value": "local_modelo_value"})
            .merge(
                ipiec_total[["year", "value"]].rename(columns={"value": "ipiec_value"}),
                on="year",
                how="inner",
            )
        )
        annual_validation["abs_diff"] = annual_validation["local_modelo_value"] - annual_validation["ipiec_value"]
        annual_validation["pct_diff"] = np.where(
            annual_validation["ipiec_value"] == 0,
            np.nan,
            annual_validation["abs_diff"] / annual_validation["ipiec_value"] * 100,
        )

    # Sector contributions from local VABk annual values
    local_vabk = local[local["sheet"] == "VABk"].copy()
    local_vabk["sector_code"] = local_vabk["series_name"].str.extract(r"\[(.*?)\]", expand=False).fillna("")
    local_vabk["sector_code"] = local_vabk["sector_code"].str.upper()

    total_candidates = local_vabk[
        local_vabk["canonical_series_name"].str.contains("valor agregado", na=False)
        | local_vabk["canonical_series_name"].str.contains("producto geografico bruto", na=False)
    ].copy()
    total_series = _pick_best_series(total_candidates, ["valor agregado", "producto geografico bruto"])

    sectors = local_vabk[local_vabk["sector_code"].str.fullmatch(r"[A-P]")].copy()
    if sectors.empty or total_series.empty:
        sector_contrib = pd.DataFrame()
    else:
        sectors = sectors[["year", "sector_code", "series_name", "value"]].copy()
        sectors = sectors.sort_values(["sector_code", "year"])
        sectors["sector_growth_abs"] = sectors.groupby("sector_code")["value"].diff()

        totals = total_series[["year", "value"]].rename(columns={"value": "total_value"}).copy()
        totals = totals.sort_values("year")
        totals["total_growth_abs"] = totals["total_value"].diff()

        sector_contrib = sectors.merge(totals, on="year", how="left")
        sector_contrib["contribution_pct"] = np.where(
            sector_contrib["total_growth_abs"] == 0,
            np.nan,
            sector_contrib["sector_growth_abs"] / sector_contrib["total_growth_abs"] * 100,
        )

    # Bridge candidates: monthly high-frequency mapped to annual PGB targets.
    monthly = df[(df["freq"] == "M") & (df["value"].notna())].copy()
    monthly["year"] = monthly["date"].dt.year
    bridge = (
        monthly.groupby(["year", "series_uid", "series_name"], dropna=False)["value"]
        .mean()
        .reset_index()
        .rename(columns={"value": "annualized_monthly_mean"})
    )
    if not total_series.empty and not bridge.empty:
        target = total_series[["year", "value"]].rename(columns={"value": "target_pgb_vabk"})
        bridge = bridge.merge(target, on="year", how="inner")
    return {
        "pgb_annual_validation": annual_validation,
        "pgb_sector_contrib": sector_contrib,
        "pgb_bridge_candidates": bridge,
    }

