from __future__ import annotations

from datetime import date
from pathlib import Path
import shutil
import traceback

import pandas as pd

from tdf_pipeline.analytics.causality import run_granger_scan, run_local_projections, run_var_irf
from tdf_pipeline.analytics.correlations import compute_lagged_correlations
from tdf_pipeline.analytics.structural_pgb import compute_pgb_structural_summary
from tdf_pipeline.analytics.transformations import compute_standard_transforms, prepare_wide_panel
from tdf_pipeline.config import Paths
from tdf_pipeline.io.downloader import download_ipiec_files
from tdf_pipeline.io.ipiec_registry import IpiecRegistryBuilder
from tdf_pipeline.processing.extract_ipiec_workbooks import extract_ipiec_series
from tdf_pipeline.processing.extract_local_workbooks import extract_all_local_sources
from tdf_pipeline.processing.extract_bem_pep_ce import run as extract_bem_pep_ce_run
from tdf_pipeline.processing.extract_ipiec_targeted import run as extract_ipiec_targeted_run
from tdf_pipeline.processing.extract_iibb_sectoral import run as extract_iibb_sectoral_run
from tdf_pipeline.processing.harmonize_panel import build_unified_panel
from tdf_pipeline.processing.pgb_integration import build_pgb_validation_tables
from tdf_pipeline.processing.qa_checks import run_data_quality_checks
from tdf_pipeline.utils_logging import build_logger


def _write_table(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_path.with_suffix(".csv")
    if df is None:
        pd.DataFrame().to_csv(csv_path, index=False)
        return
    try:
        df.to_parquet(output_path, index=False)
    except Exception as e:
        logger = build_logger("tdf_pipeline")
        logger.warning("Failed to write parquet %s: %s", output_path, e)
    df.to_csv(csv_path, index=False)


def _snapshot_tag(snapshot_date: date) -> str:
    return snapshot_date.strftime("%Y%m")


def run_monthly_pipeline(paths: Paths, snapshot_date: date | None = None) -> dict[str, pd.DataFrame]:
    snap = snapshot_date or date.today().replace(day=1)
    tag = _snapshot_tag(snap)
    logger = build_logger("tdf_pipeline", paths.logs / f"pipeline_{tag}.log")
    logger.info("Starting monthly pipeline for snapshot=%s", snap.isoformat())

    for base in [
        paths.registry,
        paths.raw_ipiec,
        paths.raw_local,
        paths.staged,
        paths.curated,
        paths.analytics,
        paths.quality,
        paths.notebooks,
    ]:
        base.mkdir(parents=True, exist_ok=True)

    # Preserve local source workbooks in raw/local snapshot.
    if paths.local_bem_pep_ce.exists():
        shutil.copy2(paths.local_bem_pep_ce, paths.raw_local / paths.local_bem_pep_ce.name)
    if paths.local_pgb_closure.exists():
        shutil.copy2(paths.local_pgb_closure, paths.raw_local / paths.local_pgb_closure.name)

    # 1) Registry
    registry_builder = IpiecRegistryBuilder()
    registry_df = registry_builder.build(snapshot_date=snap)
    _write_table(registry_df, paths.registry / f"ipiec_registry_{tag}.parquet")
    _write_table(registry_df, paths.registry / "ipiec_registry_latest.parquet")
    logger.info("Registry built with %s rows", len(registry_df))

    # 2) Download
    download_df = download_ipiec_files(registry_df=registry_df, output_dir=paths.raw_ipiec)
    _write_table(download_df, paths.registry / f"ipiec_download_manifest_{tag}.parquet")
    _write_table(download_df, paths.registry / "ipiec_download_manifest_latest.parquet")
    logger.info(
        "Downloads done. ok=%s errors=%s",
        int(download_df["download_status"].isin(["downloaded", "existing"]).sum()),
        int(download_df["download_status"].eq("error").sum()),
    )

    # 3) Extraction
    local_outputs = extract_all_local_sources(
        bem_pep_ce_path=paths.local_bem_pep_ce,
        pgb_closure_path=paths.local_pgb_closure,
        snapshot_date=snap,
    )
    ipiec_outputs = extract_ipiec_series(registry_df=registry_df, downloaded_df=download_df, snapshot_date=snap)

    _write_table(local_outputs["series"], paths.staged / "local_series.parquet")
    _write_table(local_outputs["catalog"], paths.staged / "local_catalog.parquet")
    _write_table(local_outputs["controls"], paths.staged / "local_controls.parquet")
    _write_table(ipiec_outputs["series"], paths.staged / "ipiec_series.parquet")
    _write_table(ipiec_outputs["catalog"], paths.staged / "ipiec_catalog.parquet")
    _write_table(ipiec_outputs["controls"], paths.staged / "ipiec_controls.parquet")
    _write_table(ipiec_outputs["log"], paths.staged / "ipiec_extract_log.parquet")
    logger.info(
        "Extraction complete. local_rows=%s ipiec_rows=%s",
        len(local_outputs["series"]),
        len(ipiec_outputs["series"]),
    )

    # 3b) Specialized extractors for the critical datasets the generic parser misses.
    # Failures are collected and persisted as an explicit extractor_failures table
    # so downstream steps can check what data is missing, rather than silently
    # continuing with an incomplete panel.
    _extractor_failures: list[dict] = []
    for _name, _fn in [
        ("bem_pep_ce", extract_bem_pep_ce_run),
        ("ipiec_targeted", extract_ipiec_targeted_run),
        ("iibb_sectoral", extract_iibb_sectoral_run),
    ]:
        try:
            _fn()
            logger.info("Extractor %s complete.", _name)
        except Exception as e:
            logger.error(
                "Extractor %s FAILED — downstream data may be incomplete. Error: %s\n%s",
                _name, e, traceback.format_exc(),
            )
            _extractor_failures.append({"extractor": _name, "error": str(e)})

    if _extractor_failures:
        _fail_df = pd.DataFrame(_extractor_failures)
        _write_table(_fail_df, paths.quality / "extractor_failures.parquet")
        logger.error(
            "%d extractor(s) failed: %s — check quality/extractor_failures.csv",
            len(_extractor_failures),
            [f["extractor"] for f in _extractor_failures],
        )
    else:
        logger.info("All specialized extractors succeeded.")

    # 4) Harmonization
    unified = build_unified_panel(
        local_series=local_outputs["series"],
        ipiec_series=ipiec_outputs["series"],
    )
    panel_raw = unified["panel_raw"].copy()
    panel_dedup = unified["panel_dedup"].copy()
    overlap_report = unified["overlap_report"]
    coverage = unified["coverage"]

    _write_table(panel_raw, paths.curated / "series_panel_raw.parquet")
    _write_table(panel_dedup, paths.curated / "series_panel.parquet")
    _write_table(overlap_report, paths.curated / "overlap_report.parquet")
    _write_table(coverage, paths.curated / "series_coverage.parquet")
    logger.info(
        "Harmonization complete. raw_rows=%s dedup_rows=%s overlaps=%s",
        len(panel_raw),
        len(panel_dedup),
        len(overlap_report),
    )

    # 5) PGB integration
    pgb_tables = build_pgb_validation_tables(panel_dedup)
    for name, table in pgb_tables.items():
        _write_table(table, paths.analytics / f"{name}.parquet")

    # 6) Quality checks
    combined_controls = pd.concat([local_outputs["controls"], ipiec_outputs["controls"]], ignore_index=True)
    qa_tables = run_data_quality_checks(
        registry_df=registry_df,
        download_df=download_df,
        panel_raw=panel_raw,
        panel_dedup=panel_dedup,
        overlap_report=overlap_report,
        controls_df=combined_controls,
    )
    for name, table in qa_tables.items():
        _write_table(table, paths.quality / f"{name}.parquet")
    logger.info("QA checks generated: %s", ", ".join(sorted(qa_tables.keys())))

    # 7) Advanced analytics
    monthly_wide = prepare_wide_panel(panel_dedup, freq="M", min_non_na=24)
    transforms = compute_standard_transforms(monthly_wide)
    for t_name, t_df in transforms.items():
        _write_table(t_df.reset_index(), paths.analytics / f"monthly_{t_name}.parquet")

    corr_df = compute_lagged_correlations(transforms["pct1"], max_lag=12)
    _write_table(corr_df, paths.analytics / "lagged_correlations.parquet")

    granger_df = run_granger_scan(transforms["pct1"], max_lag=6)
    _write_table(granger_df, paths.analytics / "granger_scan.parquet")

    selected_for_var = list(transforms["pct1"].columns[: min(6, len(transforms["pct1"].columns))])
    var_irf_df, var_diag = run_var_irf(transforms["pct1"], selected_series=selected_for_var, max_lags=4, irf_horizon=8)
    _write_table(var_irf_df, paths.analytics / "var_irf.parquet")
    _write_table(pd.DataFrame([var_diag]) if var_diag else pd.DataFrame(), paths.analytics / "var_diagnostics.parquet")

    if len(selected_for_var) >= 2:
        lp_df = run_local_projections(
            transforms["pct1"],
            target_series_uid=selected_for_var[0],
            impulse_series_uid=selected_for_var[1],
            horizons=8,
            lags=2,
        )
    else:
        lp_df = pd.DataFrame()
    _write_table(lp_df, paths.analytics / "local_projections.parquet")

    structural = compute_pgb_structural_summary(pgb_tables["pgb_sector_contrib"])
    for name, table in structural.items():
        _write_table(table, paths.analytics / f"{name}.parquet")

    logger.info("Advanced analytics complete.")
    return {
        "registry": registry_df,
        "downloads": download_df,
        "panel_raw": panel_raw,
        "panel_dedup": panel_dedup,
        "qa_registry_summary": qa_tables["registry_summary"],
    }
