from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tdf_pipeline.config import CANONICAL_SERIES_COLUMNS


def ensure_canonical_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in CANONICAL_SERIES_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out = out[CANONICAL_SERIES_COLUMNS].copy()
    if not out.empty:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out["value"] = pd.to_numeric(out["value"], errors="coerce")
        out["source_priority"] = pd.to_numeric(out["source_priority"], errors="coerce").fillna(0).astype(int)
    return out


def deduplicate_by_priority(panel_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if panel_df.empty:
        return panel_df.copy(), pd.DataFrame()

    df = panel_df.copy()
    df["overlap_key"] = (
        df["canonical_series_name"].fillna("")
        + "|"
        + df["unit"].fillna("")
        + "|"
        + df["freq"].fillna("")
        + "|"
        + df["geo_level"].fillna("")
        + "|"
        + df["date"].astype(str)
    )
    dup = df[df.duplicated("overlap_key", keep=False)].copy()
    if dup.empty:
        return df.drop(columns=["overlap_key"]), pd.DataFrame()

    dup["rank_priority"] = dup.groupby("overlap_key")["source_priority"].rank(method="first", ascending=False)
    chosen_dup = dup[dup["rank_priority"] == 1].copy()
    no_dup = df[~df["overlap_key"].isin(dup["overlap_key"])].copy()
    dedup = pd.concat([no_dup, chosen_dup[df.columns]], ignore_index=True)

    overlap_report = (
        dup.groupby("overlap_key", dropna=False)
        .agg(
            n_candidates=("source_file", "count"),
            selected_priority=("source_priority", "max"),
            selected_source=("source_file", lambda x: sorted(set(x))[0]),
            sources=("source_file", lambda x: "|".join(sorted(set(map(str, x))))),
        )
        .reset_index()
    )
    return dedup.drop(columns=["overlap_key"]), overlap_report


def build_unified_panel(
    local_series: pd.DataFrame,
    ipiec_series: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    local = ensure_canonical_schema(local_series)
    ipiec = ensure_canonical_schema(ipiec_series)
    panel = pd.concat([local, ipiec], ignore_index=True)
    panel["source_family"] = np.where(
        panel["source_priority"] >= 300,
        "ipiec_portal",
        np.where(panel["source_priority"] >= 200, "modelo_cierre_local", "datos_informes_local"),
    )
    panel["series_uid"] = (
        panel["source_dataset"].fillna("").astype(str)
        + "::"
        + panel["sheet"].fillna("").astype(str)
        + "::"
        + panel["series_id"].fillna("").astype(str)
    )
    dedup, overlap = deduplicate_by_priority(panel)

    coverage = (
        dedup.groupby(["source_family", "source_dataset", "series_uid"], dropna=False)
        .agg(
            n_obs=("date", "count"),
            n_missing=("value", lambda x: int(pd.isna(x).sum())),
            date_min=("date", "min"),
            date_max=("date", "max"),
            freq=("freq", lambda x: x.dropna().iloc[0] if not x.dropna().empty else ""),
            unit=("unit", lambda x: x.dropna().iloc[0] if not x.dropna().empty else ""),
            series_name=("series_name", lambda x: x.dropna().iloc[0] if not x.dropna().empty else ""),
        )
        .reset_index()
    )

    return {
        "panel_raw": panel,
        "panel_dedup": dedup,
        "overlap_report": overlap,
        "coverage": coverage,
    }

