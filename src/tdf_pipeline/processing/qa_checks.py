from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def run_data_quality_checks(
    registry_df: pd.DataFrame,
    download_df: pd.DataFrame,
    panel_raw: pd.DataFrame,
    panel_dedup: pd.DataFrame,
    overlap_report: pd.DataFrame,
    controls_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    registry_summary = pd.DataFrame(
        {
            "metric": [
                "registry_rows",
                "unique_urls",
                "unique_datasets",
                "missing_last_modified",
                "missing_content_length",
            ],
            "value": [
                len(registry_df),
                registry_df["url"].nunique() if not registry_df.empty else 0,
                registry_df["source_dataset"].nunique() if not registry_df.empty else 0,
                int(registry_df["last_modified"].fillna("").eq("").sum()) if "last_modified" in registry_df.columns else 0,
                int(registry_df["content_length"].fillna("").eq("").sum()) if "content_length" in registry_df.columns else 0,
            ],
        }
    )

    download_summary = (
        download_df.groupby("download_status", dropna=False)
        .size()
        .reset_index(name="n_files")
        .sort_values("n_files", ascending=False)
    )

    source_summary = (
        panel_dedup.groupby(["source_family", "source_dataset"], dropna=False)
        .agg(
            n_rows=("series_uid", "count"),
            n_series=("series_uid", "nunique"),
            n_missing=("value", lambda x: int(pd.isna(x).sum())),
            date_min=("date", "min"),
            date_max=("date", "max"),
        )
        .reset_index()
    )

    overlap_stats = overlap_report.copy()
    if not overlap_stats.empty:
        overlap_stats["n_sources"] = overlap_stats["sources"].str.split("|").str.len()

    control_stats = (
        controls_df.groupby(["source_file", "error_token"], dropna=False)
        .size()
        .reset_index(name="n_cells")
        .sort_values("n_cells", ascending=False)
    )

    # VAB ~= VBP - CI consistency for local model where possible.
    local_model = panel_raw[
        (panel_raw["source_family"] == "modelo_cierre_local")
        & (panel_raw["sheet"].isin(["VBPk", "CIk", "VABk"]))
        & (panel_raw["value"].notna())
    ].copy()

    if local_model.empty:
        identity_check = pd.DataFrame()
    else:
        local_model["metric"] = local_model["sheet"]
        pivot = (
            local_model.pivot_table(
                index=["date", "series_name", "canonical_series_name"],
                columns="metric",
                values="value",
                aggfunc="mean",
            )
            .reset_index()
        )
        if {"VBPk", "CIk", "VABk"}.issubset(set(pivot.columns)):
            pivot["identity_residual"] = pivot["VABk"] - (pivot["VBPk"] - pivot["CIk"])
            pivot["identity_residual_abs"] = pivot["identity_residual"].abs()
            identity_check = pivot[
                ["date", "series_name", "VBPk", "CIk", "VABk", "identity_residual", "identity_residual_abs"]
            ].copy()
        else:
            identity_check = pd.DataFrame()

    # Annual-quarter coherence: annual value vs average of 4 quarters.
    q_a = panel_raw[
        (panel_raw["source_family"] == "modelo_cierre_local")
        & (panel_raw["freq"].isin(["Q", "A"]))
        & (panel_raw["value"].notna())
    ].copy()
    if q_a.empty:
        annual_quarter_check = pd.DataFrame()
    else:
        q_a["year"] = pd.to_datetime(q_a["date"]).dt.year
        q = (
            q_a[q_a["freq"] == "Q"]
            .groupby(["series_uid", "series_name", "year"], dropna=False)["value"]
            .mean()
            .reset_index(name="q_mean")
        )
        a = (
            q_a[q_a["freq"] == "A"]
            .groupby(["series_uid", "series_name", "year"], dropna=False)["value"]
            .mean()
            .reset_index(name="a_value")
        )
        annual_quarter_check = q.merge(a, on=["series_uid", "series_name", "year"], how="inner")
        annual_quarter_check["abs_diff"] = (annual_quarter_check["a_value"] - annual_quarter_check["q_mean"]).abs()

    return {
        "registry_summary": registry_summary,
        "download_summary": download_summary,
        "source_summary": source_summary,
        "overlap_stats": overlap_stats,
        "control_stats": control_stats,
        "identity_check": identity_check,
        "annual_quarter_check": annual_quarter_check,
    }

