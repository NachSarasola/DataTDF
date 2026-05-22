from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

from tdf_pipeline.config import ERROR_TOKENS, SPECIAL_TOKENS_TO_NA


NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/package/2006/relationships",
    "dr": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


@dataclass
class CellRecord:
    value: str
    cell_type: str
    formula: str | None


def col_to_num(col: str) -> int:
    n = 0
    for ch in col:
        if ch.isalpha():
            n = n * 26 + (ord(ch.upper()) - 64)
    return n


def num_to_col(num: int) -> str:
    out = ""
    n = num
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def excel_serial_to_date(serial: float | int) -> date:
    return (datetime(1899, 12, 30) + timedelta(days=float(serial))).date()


def is_numeric(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    if text == "":
        return False
    try:
        float(text)
        return True
    except ValueError:
        return False


def normalize_series_name(text: str) -> str:
    clean = (text or "").strip().lower()
    # Transliterate before stripping: á→a, é→e, ó→o, ú→u, ñ→n, ü→u, etc.
    # NFKD decomposes each accented char into base letter + combining diacritic;
    # ASCII encode then drops only the diacritic, preserving the vowel.
    clean = unicodedata.normalize("NFKD", clean).encode("ascii", errors="ignore").decode("ascii")
    clean = clean.replace("_", " ").replace("-", " ")
    clean = re.sub(r"\s+", " ", clean)
    clean = re.sub(r"[^a-z0-9 %/]", "", clean)
    return clean


def infer_geo_level(text: str) -> str:
    t = (text or "").lower()
    if any(x in t for x in ["ush", "ushuaia"]):
        return "ushuaia"
    if any(x in t for x in ["rga", "rio grande", "río grande"]):
        return "rio_grande"
    if any(x in t for x in ["tol", "tolhuin"]):
        return "tolhuin"
    if any(x in t for x in ["patagonia"]):
        return "patagonia"
    if any(x in t for x in ["nacion", "nación", "nacional"]):
        return "nacional"
    return "provincial"


def infer_freq_from_dates(dates: list[date]) -> str:
    if len(dates) < 2:
        return "unknown"
    ords = sorted({d.toordinal() for d in dates})
    if len(ords) < 2:
        return "unknown"
    diffs = [ords[i + 1] - ords[i] for i in range(len(ords) - 1)]
    median_diff = int(np.median(diffs))
    if 27 <= median_diff <= 32:
        return "M"
    if 85 <= median_diff <= 95:
        return "Q"
    if 175 <= median_diff <= 190:
        return "S"
    if 360 <= median_diff <= 370:
        return "A"
    return "irregular"


class WorkbookXML:
    def __init__(self, workbook_path: Path):
        self.workbook_path = Path(workbook_path)
        self._zip = zipfile.ZipFile(self.workbook_path, "r")
        self._names = set(self._zip.namelist())
        self.shared_strings = self._load_shared_strings()
        self.sheet_map = self._load_sheet_map()
        self.external_links = self._load_external_links()

    def close(self) -> None:
        self._zip.close()

    def _load_shared_strings(self) -> list[str]:
        out: list[str] = []
        if "xl/sharedStrings.xml" not in self._names:
            return out
        root = ET.fromstring(self._zip.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", NS):
            text = "".join((t.text or "") for t in si.findall(".//m:t", NS))
            out.append(text)
        return out

    def _load_sheet_map(self) -> dict[str, str]:
        wb = ET.fromstring(self._zip.read("xl/workbook.xml"))
        rels = ET.fromstring(self._zip.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {
            rel.attrib["Id"]: rel.attrib["Target"] for rel in rels.findall("r:Relationship", NS)
        }
        out: dict[str, str] = {}
        for sh in wb.findall("m:sheets/m:sheet", NS):
            name = sh.attrib.get("name", "")
            rid = sh.attrib.get(
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            )
            target = rid_to_target.get(rid, "")
            if target.startswith("/"):
                path = target.lstrip("/")
            else:
                path = target if target.startswith("xl/") else f"xl/{target}"
            out[name] = path
        return out

    def _load_external_links(self) -> list[str]:
        links: list[str] = []
        for name in self._names:
            if name.startswith("xl/externalLinks/externalLink") and name.endswith(".xml"):
                rel_name = name.replace("externalLinks/", "externalLinks/_rels/") + ".rels"
                if rel_name not in self._names:
                    continue
                rels = ET.fromstring(self._zip.read(rel_name))
                for rel in rels.findall("r:Relationship", NS):
                    target = rel.attrib.get("Target", "").strip()
                    if target:
                        links.append(target)
        return sorted(set(links))

    @property
    def sheet_names(self) -> list[str]:
        return list(self.sheet_map.keys())

    def read_sheet(self, sheet_name: str) -> dict[int, dict[int, CellRecord]]:
        if sheet_name not in self.sheet_map:
            raise KeyError(f"Sheet not found: {sheet_name}")
        path = self.sheet_map[sheet_name]
        root = ET.fromstring(self._zip.read(path))
        table: dict[int, dict[int, CellRecord]] = {}
        for row in root.findall("m:sheetData/m:row", NS):
            r_idx = int(row.attrib.get("r", "0"))
            table.setdefault(r_idx, {})
            for cell in row.findall("m:c", NS):
                ref = cell.attrib.get("r", "")
                col = "".join(ch for ch in ref if ch.isalpha())
                c_idx = col_to_num(col)
                cell_type = cell.attrib.get("t", "n")
                formula_node = cell.find("m:f", NS)
                formula = formula_node.text if formula_node is not None else None

                value_text: str | None = None
                if cell_type == "inlineStr":
                    text_node = cell.find("m:is/m:t", NS)
                    value_text = text_node.text if text_node is not None else None
                else:
                    value_node = cell.find("m:v", NS)
                    value_text = value_node.text if value_node is not None else None

                if value_text is None:
                    continue
                if cell_type == "s":
                    try:
                        parsed_value = self.shared_strings[int(value_text)]
                    except Exception:
                        parsed_value = value_text
                else:
                    parsed_value = value_text
                table[r_idx][c_idx] = CellRecord(
                    value=str(parsed_value).strip(),
                    cell_type=cell_type,
                    formula=formula,
                )
        return table

    def detect_sheet_mode(self, table: dict[int, dict[int, CellRecord]]) -> str:
        row_date_values = self._row_date_values(table)
        col_date_values_r1 = self._col_date_values(table, 1)
        col_date_values_r2 = self._col_date_values(table, 2)
        col_dates = col_date_values_r1 if len(col_date_values_r1) >= len(col_date_values_r2) else col_date_values_r2
        year_cols = self._year_columns(table)

        if len(row_date_values) >= 8 and len(col_dates) < 8:
            return "time_rows"
        if len(col_dates) >= 8 and len(row_date_values) < 8:
            return "time_cols"
        if len(row_date_values) >= 8 and len(col_dates) >= 8:
            if len(row_date_values) >= len(col_dates):
                return "time_rows"
            return "time_cols"
        if len(year_cols) >= 8:
            return "year_cols"
        return "other"

    def _row_date_values(self, table: dict[int, dict[int, CellRecord]]) -> list[float]:
        values: list[float] = []
        for r in sorted(table):
            if r < 2:
                continue
            cell = table.get(r, {}).get(1)
            if cell is None or not is_numeric(cell.value):
                continue
            n = float(cell.value)
            if 30000 <= n <= 70000:
                values.append(n)
        return values

    def _col_date_values(self, table: dict[int, dict[int, CellRecord]], row_idx: int) -> list[float]:
        values: list[float] = []
        for c, cell in table.get(row_idx, {}).items():
            if c < 2:
                continue
            if not is_numeric(cell.value):
                continue
            n = float(cell.value)
            if 30000 <= n <= 70000:
                values.append(n)
        return values

    def _year_columns(self, table: dict[int, dict[int, CellRecord]]) -> dict[int, int]:
        best: dict[int, int] = {}
        for row_idx in [1, 2, 3, 4, 5, 6]:
            year_map: dict[int, int] = {}
            for c, cell in table.get(row_idx, {}).items():
                text = (cell.value or "").strip()
                if text.isdigit() and len(text) == 4:
                    year = int(text)
                    if 1900 <= year <= 2100:
                        year_map[c] = year
            if len(year_map) > len(best):
                best = year_map
        return best

    def extract_series(
        self,
        sheet_name: str,
        source_file: str,
        source_dataset: str,
        source_priority: int,
        vintage: str,
        methodology_ref: str = "",
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        table = self.read_sheet(sheet_name)
        mode = self.detect_sheet_mode(table)

        if mode == "time_rows":
            records = self._extract_time_rows_records(
                table=table,
                sheet_name=sheet_name,
                source_file=source_file,
                source_dataset=source_dataset,
                source_priority=source_priority,
                vintage=vintage,
                methodology_ref=methodology_ref,
            )
        elif mode == "time_cols":
            records = self._extract_time_cols_records(
                table=table,
                sheet_name=sheet_name,
                source_file=source_file,
                source_dataset=source_dataset,
                source_priority=source_priority,
                vintage=vintage,
                methodology_ref=methodology_ref,
            )
        elif mode == "year_cols":
            records = self._extract_year_cols_records(
                table=table,
                sheet_name=sheet_name,
                source_file=source_file,
                source_dataset=source_dataset,
                source_priority=source_priority,
                vintage=vintage,
                methodology_ref=methodology_ref,
            )
        else:
            records = []

        series_df = pd.DataFrame.from_records(records)
        if series_df.empty:
            series_df = pd.DataFrame(
                columns=[
                    "source_file",
                    "source_dataset",
                    "source_priority",
                    "vintage",
                    "sheet",
                    "series_id",
                    "series_name",
                    "canonical_series_name",
                    "unit",
                    "freq",
                    "geo_level",
                    "date",
                    "value",
                    "is_missing_token",
                    "missing_token",
                    "is_error_token",
                    "error_token",
                    "is_formula_cached",
                    "methodology_ref",
                ]
            )

        catalog_df = self._build_catalog(series_df)
        error_df = self._extract_error_cells(table, sheet_name, source_file, source_dataset)
        return series_df, catalog_df, error_df

    def _extract_time_rows_records(
        self,
        table: dict[int, dict[int, CellRecord]],
        sheet_name: str,
        source_file: str,
        source_dataset: str,
        source_priority: int,
        vintage: str,
        methodology_ref: str,
    ) -> list[dict[str, Any]]:
        row_dates: dict[int, date] = {}
        for r in sorted(table):
            cell = table.get(r, {}).get(1)
            if cell is None or not is_numeric(cell.value):
                continue
            n = float(cell.value)
            if 30000 <= n <= 70000:
                row_dates[r] = excel_serial_to_date(n)
        if len(row_dates) < 8:
            return []

        freq = infer_freq_from_dates(list(row_dates.values()))
        records: list[dict[str, Any]] = []
        all_cols = sorted({c for row in table.values() for c in row.keys()})
        for c in all_cols:
            if c == 1:
                continue
            values = [table.get(r, {}).get(c, CellRecord("", "", None)).value for r in row_dates]
            numeric_count = sum(is_numeric(v) for v in values)
            if numeric_count < 8:
                continue
            if numeric_count / max(1, len(values)) < 0.5:
                continue

            header_1 = table.get(1, {}).get(c, CellRecord("", "", None)).value
            header_2 = table.get(2, {}).get(c, CellRecord("", "", None)).value
            series_name = header_1 if header_1 else f"{sheet_name}_{num_to_col(c)}"
            unit = header_2
            if "indice" in series_name.lower() and "signos" in unit.lower():
                continue
            series_id = f"{sheet_name}:{num_to_col(c)}"
            canonical = normalize_series_name(series_name)

            for r, dt in row_dates.items():
                cell = table.get(r, {}).get(c, CellRecord("", "", None))
                raw = (cell.value or "").strip()
                is_err = raw in ERROR_TOKENS
                is_missing = raw in SPECIAL_TOKENS_TO_NA or is_err
                value = float(raw) if (is_numeric(raw) and not is_err) else np.nan
                records.append(
                    {
                        "source_file": source_file,
                        "source_dataset": source_dataset,
                        "source_priority": source_priority,
                        "vintage": vintage,
                        "sheet": sheet_name,
                        "series_id": series_id,
                        "series_name": series_name,
                        "canonical_series_name": canonical,
                        "unit": unit,
                        "freq": freq,
                        "geo_level": infer_geo_level(series_name),
                        "date": pd.Timestamp(dt),
                        "value": value,
                        "is_missing_token": bool(is_missing and raw != ""),
                        "missing_token": raw if is_missing else "",
                        "is_error_token": bool(is_err),
                        "error_token": raw if is_err else "",
                        "is_formula_cached": cell.formula is not None,
                        "methodology_ref": methodology_ref,
                    }
                )
        return records

    def _extract_time_cols_records(
        self,
        table: dict[int, dict[int, CellRecord]],
        sheet_name: str,
        source_file: str,
        source_dataset: str,
        source_priority: int,
        vintage: str,
        methodology_ref: str,
    ) -> list[dict[str, Any]]:
        row_idx = 2 if len(self._col_date_values(table, 2)) >= len(self._col_date_values(table, 1)) else 1
        col_dates: dict[int, date] = {}
        for c, cell in sorted(table.get(row_idx, {}).items()):
            if c < 2:
                continue
            if not is_numeric(cell.value):
                continue
            n = float(cell.value)
            if 30000 <= n <= 70000:
                col_dates[c] = excel_serial_to_date(n)
        if len(col_dates) < 8:
            return []

        freq = infer_freq_from_dates(list(col_dates.values()))
        records: list[dict[str, Any]] = []
        for r in sorted(table):
            if r <= row_idx:
                continue
            label = table.get(r, {}).get(1, CellRecord("", "", None)).value
            unit = table.get(r, {}).get(2, CellRecord("", "", None)).value if row_idx == 2 else ""
            if not label:
                continue
            if "indice" in label.lower():
                continue

            values = [table.get(r, {}).get(c, CellRecord("", "", None)).value for c in col_dates]
            numeric_count = sum(is_numeric(v) for v in values)
            if numeric_count < 5:
                continue
            if numeric_count / max(1, len(values)) < 0.5:
                continue

            series_name = label
            series_id = f"{sheet_name}:R{r}"
            canonical = normalize_series_name(series_name)
            for c, dt in col_dates.items():
                cell = table.get(r, {}).get(c, CellRecord("", "", None))
                raw = (cell.value or "").strip()
                is_err = raw in ERROR_TOKENS
                is_missing = raw in SPECIAL_TOKENS_TO_NA or is_err
                value = float(raw) if (is_numeric(raw) and not is_err) else np.nan
                records.append(
                    {
                        "source_file": source_file,
                        "source_dataset": source_dataset,
                        "source_priority": source_priority,
                        "vintage": vintage,
                        "sheet": sheet_name,
                        "series_id": series_id,
                        "series_name": series_name,
                        "canonical_series_name": canonical,
                        "unit": unit,
                        "freq": freq,
                        "geo_level": infer_geo_level(series_name),
                        "date": pd.Timestamp(dt),
                        "value": value,
                        "is_missing_token": bool(is_missing and raw != ""),
                        "missing_token": raw if is_missing else "",
                        "is_error_token": bool(is_err),
                        "error_token": raw if is_err else "",
                        "is_formula_cached": cell.formula is not None,
                        "methodology_ref": methodology_ref,
                    }
                )
        return records

    def _extract_year_cols_records(
        self,
        table: dict[int, dict[int, CellRecord]],
        sheet_name: str,
        source_file: str,
        source_dataset: str,
        source_priority: int,
        vintage: str,
        methodology_ref: str,
    ) -> list[dict[str, Any]]:
        year_cols = self._year_columns(table)
        if len(year_cols) < 8:
            return []

        records: list[dict[str, Any]] = []
        year_dates = {c: pd.Timestamp(date(y, 12, 31)) for c, y in year_cols.items()}
        first_row = min([r for r in table if r > 1], default=3)
        for r in sorted(table):
            if r <= first_row:
                continue
            label_col1 = table.get(r, {}).get(1, CellRecord("", "", None)).value
            label_col2 = table.get(r, {}).get(2, CellRecord("", "", None)).value
            label = label_col1 if label_col1 else label_col2
            if not label:
                continue

            vals = [table.get(r, {}).get(c, CellRecord("", "", None)).value for c in year_cols]
            numeric_count = sum(is_numeric(v) for v in vals)
            if numeric_count < 5:
                continue
            if numeric_count / max(1, len(vals)) < 0.5:
                continue

            unit = ""
            if label_col1 and label_col2:
                unit = label_col2 if len(label_col2) <= 30 else ""

            series_name = label
            series_id = f"{sheet_name}:R{r}"
            canonical = normalize_series_name(series_name)
            for c, ts_date in sorted(year_dates.items()):
                cell = table.get(r, {}).get(c, CellRecord("", "", None))
                raw = (cell.value or "").strip()
                is_err = raw in ERROR_TOKENS
                is_missing = raw in SPECIAL_TOKENS_TO_NA or is_err
                value = float(raw) if (is_numeric(raw) and not is_err) else np.nan
                records.append(
                    {
                        "source_file": source_file,
                        "source_dataset": source_dataset,
                        "source_priority": source_priority,
                        "vintage": vintage,
                        "sheet": sheet_name,
                        "series_id": series_id,
                        "series_name": series_name,
                        "canonical_series_name": canonical,
                        "unit": unit,
                        "freq": "A",
                        "geo_level": infer_geo_level(series_name),
                        "date": ts_date,
                        "value": value,
                        "is_missing_token": bool(is_missing and raw != ""),
                        "missing_token": raw if is_missing else "",
                        "is_error_token": bool(is_err),
                        "error_token": raw if is_err else "",
                        "is_formula_cached": cell.formula is not None,
                        "methodology_ref": methodology_ref,
                    }
                )
        return records

    def _build_catalog(self, series_df: pd.DataFrame) -> pd.DataFrame:
        if series_df.empty:
            return pd.DataFrame(
                columns=[
                    "source_file",
                    "source_dataset",
                    "sheet",
                    "series_id",
                    "series_name",
                    "canonical_series_name",
                    "unit",
                    "freq",
                    "geo_level",
                    "date_min",
                    "date_max",
                    "n_obs",
                    "n_missing",
                ]
            )
        grouped = (
            series_df.groupby(
                [
                    "source_file",
                    "source_dataset",
                    "sheet",
                    "series_id",
                    "series_name",
                    "canonical_series_name",
                    "unit",
                    "freq",
                    "geo_level",
                ],
                dropna=False,
            )
            .agg(
                date_min=("date", "min"),
                date_max=("date", "max"),
                n_obs=("date", "count"),
                n_missing=("value", lambda x: int(pd.isna(x).sum())),
            )
            .reset_index()
        )
        return grouped

    def _extract_error_cells(
        self,
        table: dict[int, dict[int, CellRecord]],
        sheet_name: str,
        source_file: str,
        source_dataset: str,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for r, cols in table.items():
            for c, cell in cols.items():
                raw = (cell.value or "").strip()
                if raw in ERROR_TOKENS:
                    rows.append(
                        {
                            "source_file": source_file,
                            "source_dataset": source_dataset,
                            "sheet": sheet_name,
                            "cell": f"{num_to_col(c)}{r}",
                            "error_token": raw,
                            "formula": cell.formula or "",
                        }
                    )
        return pd.DataFrame(rows)


def detect_workbook_errors_and_links(workbook_path: Path) -> tuple[pd.DataFrame, list[str]]:
    wb = WorkbookXML(workbook_path)
    try:
        all_errors: list[pd.DataFrame] = []
        for sheet in wb.sheet_names:
            table = wb.read_sheet(sheet)
            err = wb._extract_error_cells(
                table=table,
                sheet_name=sheet,
                source_file=workbook_path.name,
                source_dataset=sheet,
            )
            if not err.empty:
                all_errors.append(err)
        error_df = pd.concat(all_errors, ignore_index=True) if all_errors else pd.DataFrame()
        return error_df, wb.external_links
    finally:
        wb.close()
