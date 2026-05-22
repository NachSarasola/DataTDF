from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from tdf_pipeline.config import IPIEC_PGB_METHOD_URL, SOURCE_PRIORITY
from tdf_pipeline.io.excel_xml import WorkbookXML, detect_workbook_errors_and_links
from tdf_pipeline.processing.pgb_closure_parser import parse_modelo_cierre_quarterly_annual


def extract_local_workbook_series(
    workbook_path: Path,
    source_family: str,
    methodology_ref: str = "",
    snapshot_date: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    vintage = (snapshot_date or date.today().replace(day=1)).isoformat()
    source_priority = SOURCE_PRIORITY[source_family]
    wb = WorkbookXML(workbook_path)
    all_series: list[pd.DataFrame] = []
    all_catalog: list[pd.DataFrame] = []
    all_errors: list[pd.DataFrame] = []
    try:
        for sheet in wb.sheet_names:
            series_df, catalog_df, error_df = wb.extract_series(
                sheet_name=sheet,
                source_file=workbook_path.name,
                source_dataset=sheet,
                source_priority=source_priority,
                vintage=vintage,
                methodology_ref=methodology_ref,
            )
            if not series_df.empty:
                all_series.append(series_df)
            if not catalog_df.empty:
                all_catalog.append(catalog_df)
            if not error_df.empty:
                all_errors.append(error_df)
    finally:
        wb.close()

    series = pd.concat(all_series, ignore_index=True) if all_series else pd.DataFrame()
    catalog = pd.concat(all_catalog, ignore_index=True) if all_catalog else pd.DataFrame()
    err_cells = pd.concat(all_errors, ignore_index=True) if all_errors else pd.DataFrame()

    book_error_df, external_links = detect_workbook_errors_and_links(workbook_path)
    link_rows = [
        {
            "source_file": workbook_path.name,
            "source_dataset": "__workbook__",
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
    return series, catalog, err_cells, controls


def extract_all_local_sources(
    bem_pep_ce_path: Path,
    pgb_closure_path: Path,
    snapshot_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    series_1, catalog_1, errors_1, controls_1 = extract_local_workbook_series(
        workbook_path=bem_pep_ce_path,
        source_family="datos_informes_local",
        methodology_ref="",
        snapshot_date=snapshot_date,
    )
    series_2, catalog_2, errors_2, controls_2 = extract_local_workbook_series(
        workbook_path=pgb_closure_path,
        source_family="modelo_cierre_local",
        methodology_ref=IPIEC_PGB_METHOD_URL,
        snapshot_date=snapshot_date,
    )
    # Add explicit quarterly/annual parser for the PGB closure workbook.
    vintage = (snapshot_date or date.today().replace(day=1)).isoformat()
    pgb_series, pgb_controls = parse_modelo_cierre_quarterly_annual(
        workbook_path=pgb_closure_path,
        source_priority=SOURCE_PRIORITY["modelo_cierre_local"],
        vintage=vintage,
        methodology_ref=IPIEC_PGB_METHOD_URL,
    )
    if not pgb_series.empty:
        series_2 = pd.concat([series_2, pgb_series], ignore_index=True)
    if not pgb_controls.empty:
        controls_2 = pd.concat([controls_2, pgb_controls], ignore_index=True)

    return {
        "series": pd.concat([series_1, series_2], ignore_index=True),
        "catalog": pd.concat([catalog_1, catalog_2], ignore_index=True),
        "error_cells": pd.concat([errors_1, errors_2], ignore_index=True),
        "controls": pd.concat([controls_1, controls_2], ignore_index=True),
    }
