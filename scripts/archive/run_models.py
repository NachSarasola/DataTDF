from __future__ import annotations

import pandas as pd

from tdf_pipeline.analytics.bridge_nowcasting import run_bridge_screening
from tdf_pipeline.analytics.causality import run_granger_scan, run_local_projections, run_var_irf
from tdf_pipeline.analytics.correlations import compute_lagged_correlations
from tdf_pipeline.analytics.structural_pgb import compute_pgb_structural_summary
from tdf_pipeline.analytics.transformations import compute_standard_transforms, prepare_wide_panel
from tdf_pipeline.config import Paths


def _read_table(path):
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception:
            return pd.read_csv(path.with_suffix(".csv"))
    return pd.DataFrame()


def _write_table(df, path):
    try:
        df.to_parquet(path, index=False)
    except Exception:
        pass
    df.to_csv(path.with_suffix(".csv"), index=False)


def main() -> None:
    paths = Paths()
    panel = _read_table(paths.curated / "series_panel.parquet")
    pgb_sector = _read_table(paths.analytics / "pgb_sector_contrib.parquet")
    pgb_bridge = _read_table(paths.analytics / "pgb_bridge_candidates.parquet")

    monthly_wide = prepare_wide_panel(panel, freq="M", min_non_na=24)
    transforms = compute_standard_transforms(monthly_wide)
    for t_name, t_df in transforms.items():
        _write_table(t_df.reset_index(), paths.analytics / f"monthly_{t_name}.parquet")

    corr_df = compute_lagged_correlations(transforms["pct1"], max_lag=12)
    _write_table(corr_df, paths.analytics / "lagged_correlations.parquet")

    granger_df = run_granger_scan(transforms["pct1"], max_lag=6)
    _write_table(granger_df, paths.analytics / "granger_scan.parquet")

    selected = list(transforms["pct1"].columns[: min(6, len(transforms["pct1"].columns))])
    var_irf_df, diag = run_var_irf(transforms["pct1"], selected_series=selected, max_lags=4, irf_horizon=8)
    _write_table(var_irf_df, paths.analytics / "var_irf.parquet")
    _write_table(pd.DataFrame([diag]) if diag else pd.DataFrame(), paths.analytics / "var_diagnostics.parquet")

    if len(selected) >= 2:
        lp_df = run_local_projections(
            transforms["pct1"],
            target_series_uid=selected[0],
            impulse_series_uid=selected[1],
            horizons=8,
            lags=2,
        )
        _write_table(lp_df, paths.analytics / "local_projections.parquet")

    structural = compute_pgb_structural_summary(pgb_sector)
    for name, table in structural.items():
        _write_table(table, paths.analytics / f"{name}.parquet")

    bridge = run_bridge_screening(pgb_bridge, top_k=20)
    for name, table in bridge.items():
        _write_table(table, paths.analytics / f"bridge_{name}.parquet")
    print("Modeling completed.")


if __name__ == "__main__":
    main()

