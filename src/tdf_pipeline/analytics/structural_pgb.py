from __future__ import annotations

import numpy as np
import pandas as pd


def compute_pgb_structural_summary(pgb_sector_contrib: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if pgb_sector_contrib.empty:
        return {"sector_stats": pd.DataFrame(), "regime_flags": pd.DataFrame()}

    df = pgb_sector_contrib.copy()
    df = df.sort_values(["sector_code", "year"])
    sector_stats = (
        df.groupby("sector_code", dropna=False)
        .agg(
            mean_contribution_pct=("contribution_pct", "mean"),
            std_contribution_pct=("contribution_pct", "std"),
            mean_growth_abs=("sector_growth_abs", "mean"),
            observations=("year", "count"),
        )
        .reset_index()
    )

    # Simple regime flags: contribution outliers by sector z-score > 2.
    z_df = df[["sector_code", "year", "contribution_pct"]].copy()
    z_df["sector_mean"] = z_df.groupby("sector_code")["contribution_pct"].transform("mean")
    z_df["sector_std"] = z_df.groupby("sector_code")["contribution_pct"].transform("std")
    z_df["z_score"] = np.where(
        z_df["sector_std"].fillna(0) == 0,
        np.nan,
        (z_df["contribution_pct"] - z_df["sector_mean"]) / z_df["sector_std"],
    )
    regime_flags = z_df[z_df["z_score"].abs() >= 2].copy()
    return {"sector_stats": sector_stats, "regime_flags": regime_flags}

