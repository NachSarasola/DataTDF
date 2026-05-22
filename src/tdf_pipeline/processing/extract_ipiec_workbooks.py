from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from tdf_pipeline.io.excel_xml import WorkbookXML, detect_workbook_errors_and_links


def _is_xlsx(path: Path) -> bool:
    return path.suffix.lower() == ".xlsx"


def extract_ipiec_series(
    registry_df: pd.DataFrame,
    downloaded_df: pd.DataFrame,
    snapshot_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    vintage = (snapshot_date or date.today().replace(day=1)).isoformat()
    rows_series: list[pd.DataFrame] = []
    rows_catalog: list[pd.DataFrame] = []
    rows_errors: list[pd.DataFrame] = []
    rows_controls: list[pd.DataFrame] = []
    extraction_log: list[dict[str, Any]] = []

    ok_downloads = downloaded_df[downloaded_df["download_status"].isin(["downloaded", "existing"])].copy()
    merged = ok_downloads.merge(
        registry_df[
            [
                "source_dataset",
                "url",
                "methodology_ref",
                "source_priority",
            ]
        ],
        on=["source_dataset", "url"],
        how="left",
    )

    for _, rec in merged.iterrows():
        local_path = Path(str(rec["local_path"]))
        if not local_path.exists() or not _is_xlsx(local_path):
            extraction_log.append(
                {
                    "source_dataset": rec["source_dataset"],
                    "local_path": str(local_path),
                    "status": "skipped_non_xlsx",
                    "error": "",
                }
            )
            continue

        try:
            wb = WorkbookXML(local_path)
            for sheet in wb.sheet_names:
                series_df, catalog_df, error_df = wb.extract_series(
                    sheet_name=sheet,
                    source_file=local_path.name,
                    source_dataset=str(rec["source_dataset"]),
                    source_priority=int(rec.get("source_priority", 300)),
                    vintage=vintage,
                    methodology_ref=str(rec.get("methodology_ref", "")),
                )
                if not series_df.empty:
                    rows_series.append(series_df)
                if not catalog_df.empty:
                    rows_catalog.append(catalog_df)
                if not error_df.empty:
                    rows_errors.append(error_df)
            wb.close()

            book_error_df, external_links = detect_workbook_errors_and_links(local_path)
            link_rows = [
                {
                    "source_file": local_path.name,
                    "source_dataset": rec["source_dataset"],
                    "sheet": "__workbook__",
                    "cell": "",
                    "error_token": "EXTERNAL_LINK",
                    "formula": link,
                }
                for link in external_links
            ]
            ext_df = pd.DataFrame(link_rows)
            controls = (
                pd.concat([book_error_df, ext_df], ignore_index=True)
                if (not book_error_df.empty or not ext_df.empty)
                else pd.DataFrame(columns=["source_file", "source_dataset", "sheet", "cell", "error_token", "formula"])
            )
            rows_controls.append(controls)
            extraction_log.append(
                {
                    "source_dataset": rec["source_dataset"],
                    "local_path": str(local_path),
                    "status": "ok",
                    "error": "",
                }
            )
        except Exception as exc:  # noqa: BLE001
            extraction_log.append(
                {
                    "source_dataset": rec["source_dataset"],
                    "local_path": str(local_path),
                    "status": "error",
                    "error": str(exc),
                }
            )

    return {
        "series": pd.concat(rows_series, ignore_index=True) if rows_series else pd.DataFrame(),
        "catalog": pd.concat(rows_catalog, ignore_index=True) if rows_catalog else pd.DataFrame(),
        "error_cells": pd.concat(rows_errors, ignore_index=True) if rows_errors else pd.DataFrame(),
        "controls": pd.concat(rows_controls, ignore_index=True) if rows_controls else pd.DataFrame(),
        "log": pd.DataFrame(extraction_log),
    }

