from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tdf_pipeline.io.excel_xml import (
    CellRecord,
    WorkbookXML,
    infer_geo_level,
    normalize_series_name,
)
from tdf_pipeline.config import ERROR_TOKENS, PGB_EXCLUDED_YEAR, SPECIAL_TOKENS_TO_NA


PGB_METRIC_SHEETS = ["VBPk", "CIk", "VABk", "VBPc", "CIc", "VABc"]


def _quarter_end(year: int, q: int) -> date:
    if q == 1:
        return date(year, 3, 31)
    if q == 2:
        return date(year, 6, 30)
    if q == 3:
        return date(year, 9, 30)
    return date(year, 12, 31)


def _extract_year_columns(row6: dict[int, CellRecord]) -> list[tuple[int, int]]:
    year_cols: list[tuple[int, int]] = []
    for col, cell in sorted(row6.items()):
        text = (cell.value or "").strip()
        if text.isdigit() and len(text) == 4:
            year = int(text)
            if 1900 <= year <= 2100:
                year_cols.append((col, year))
    return year_cols


def parse_modelo_cierre_quarterly_annual(
    workbook_path: Path,
    source_priority: int,
    vintage: str,
    methodology_ref: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    wb = WorkbookXML(workbook_path)
    records: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    try:
        for sheet in PGB_METRIC_SHEETS:
            if sheet not in wb.sheet_names:
                continue
            table = wb.read_sheet(sheet)
            row6 = table.get(6, {})
            year_cols = _extract_year_columns(row6)
            if not year_cols:
                continue

            period_map: dict[int, tuple[str, pd.Timestamp, int]] = {}
            for year_col, year in year_cols:
                period_map[year_col] = ("A", pd.Timestamp(date(year, 12, 31)), year)
                q_cols = [year_col - 4, year_col - 3, year_col - 2, year_col - 1]
                for q_idx, q_col in enumerate(q_cols, start=1):
                    period_map[q_col] = ("Q", pd.Timestamp(_quarter_end(year, q_idx)), year)

            default_unit = table.get(3, {}).get(2, CellRecord("", "", None)).value
            default_unit = default_unit.replace("Unidad:", "").strip() if default_unit else ""

            for row_idx in sorted(table):
                if row_idx < 8:
                    continue
                code = table.get(row_idx, {}).get(1, CellRecord("", "", None)).value
                label = table.get(row_idx, {}).get(2, CellRecord("", "", None)).value
                if not label:
                    continue
                values = [table.get(row_idx, {}).get(c, CellRecord("", "", None)).value for c in period_map]
                numeric_count = 0
                for val in values:
                    try:
                        float(str(val).strip())
                        numeric_count += 1
                    except Exception:
                        pass
                if numeric_count < 8:
                    continue

                series_name = f"{label}" if not code else f"{label} [{code}]"
                canonical = normalize_series_name(series_name)
                series_id = f"{sheet}:R{row_idx}"
                for col_idx, (freq, ts_date, year) in sorted(period_map.items()):
                    cell = table.get(row_idx, {}).get(col_idx, CellRecord("", "", None))
                    raw = (cell.value or "").strip()
                    is_err = raw in ERROR_TOKENS
                    is_missing = raw in SPECIAL_TOKENS_TO_NA or is_err
                    try:
                        value = float(raw) if not is_err else np.nan
                    except Exception:
                        value = np.nan
                    records.append(
                        {
                            "source_file": workbook_path.name,
                            "source_dataset": sheet,
                            "source_priority": source_priority,
                            "vintage": vintage,
                            "sheet": sheet,
                            "series_id": series_id,
                            "series_name": series_name,
                            "canonical_series_name": canonical,
                            "unit": default_unit,
                            "freq": freq,
                            "geo_level": infer_geo_level(series_name),
                            "date": ts_date,
                            "value": value,
                            "is_missing_token": bool(is_missing and raw != ""),
                            "missing_token": raw if is_missing else "",
                            "is_error_token": bool(is_err),
                            "error_token": raw if is_err else "",
                            "is_formula_cached": cell.formula is not None,
                            "methodology_ref": methodology_ref,
                            "pgb_year": year,
                            "is_pgb_baseline_valid": year <= (PGB_EXCLUDED_YEAR - 1),
                        }
                    )
                    if is_err:
                        control_rows.append(
                            {
                                "source_file": workbook_path.name,
                                "source_dataset": sheet,
                                "sheet": sheet,
                                "cell": f"{col_idx}:{row_idx}",
                                "error_token": raw,
                                "formula": cell.formula or "",
                            }
                        )

        df = pd.DataFrame.from_records(records)
        controls = pd.DataFrame.from_records(control_rows)
        return df, controls
    finally:
        wb.close()

