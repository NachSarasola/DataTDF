from __future__ import annotations

import pandas as pd


def prepare_wide_panel(
    panel_df: pd.DataFrame,
    freq: str = "M",
    min_non_na: int = 24,
) -> pd.DataFrame:
    df = panel_df.copy()
    df = df[(df["freq"] == freq) & (df["value"].notna())]
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot_table(index="date", columns="series_uid", values="value", aggfunc="mean").sort_index()
    keep_cols = [col for col in wide.columns if wide[col].notna().sum() >= min_non_na]
    return wide[keep_cols].copy()


def compute_standard_transforms(wide_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if wide_df.empty:
        return {"level": wide_df, "diff1": wide_df, "pct1": wide_df, "yoy": wide_df}
    level = wide_df.copy()
    diff1 = level.diff(1)
    pct1 = level.pct_change(1)
    yoy = level.pct_change(12)
    return {"level": level, "diff1": diff1, "pct1": pct1, "yoy": yoy}

