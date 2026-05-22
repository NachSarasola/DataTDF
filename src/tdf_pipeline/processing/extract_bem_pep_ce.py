"""Extract series from datos_informes_R.xlsx (BEM/PEP/CE).

The current generic OOXML parser fails to extract this file correctly because:
    1. Dates are stored as Excel serial numbers (44927 = 2023-01-01) in column A.
    2. Sheet layouts are heterogeneous: some have "fecha (x mes)" in A1, others
       "Indice" with unit info packed in A2.
    3. Many sheets have multiple frequency indicators (M, Q, S) mixed.

This extractor reads each sheet with explicit schema knowledge:
    - Row 1: series names per column (col A = "fecha (x mes)" or "Indice")
    - Row 2: unit (col A) and possibly continued series names
    - Row 3+: data with Excel serial date in col A

Output: data/staged/bem_pep_ce_series.parquet with canonical schema.
"""
from __future__ import annotations

import logging
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR  = Path(__file__).resolve().parents[3]
STAGED    = ROOT_DIR / "data" / "staged"
XLSX_FILE = ROOT_DIR / "datos_informes_R.xlsx"

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

# Sheets to skip (index/navigation sheets without time-series data)
SKIP_SHEETS = {
    "Indice", "signos", "notas_BEM",
    "BEM", "CE", "PEP",  # index sheets (links to others)
    "BEM_13_RES", "BEM_13_NRES",  # one-line summary sheets (BEM_13 has the full data)
    "PEP_4_exp", "PEP_4_imp", "CE_exp", "CE_imp",  # comercio exterior detallado por país
    "PEP_6_Ing_prov",    # wide format año×provincia, complex
}

# Sheet → frequency mapping
SHEET_FREQ = {
    "BEM_4": "Q",        # trimestre (PEA, tasa actividad)
    "PEP_5_t": "Q",      # trimestre (PEA TDF)
    "PEP_5_s": "S",      # semestre
}
DEFAULT_FREQ = "M"


def _load_shared_strings(z: zipfile.ZipFile) -> dict[int, str]:
    ss: dict[int, str] = {}
    if "xl/sharedStrings.xml" not in z.namelist():
        return ss
    with z.open("xl/sharedStrings.xml") as f:
        tree = ET.parse(f)
    for i, si in enumerate(tree.getroot().iter(f"{NS}si")):
        txt = "".join(t.text or "" for t in si.iter(f"{NS}t"))
        ss[i] = txt
    return ss


def _read_sheet(z: zipfile.ZipFile, path: str, ss: dict[int, str]) -> dict[tuple[int, str], str]:
    """Read all cells from a sheet as {(row_int, col_letter): value}."""
    with z.open(path) as f:
        tree = ET.parse(f)
    cells: dict[tuple[int, str], str] = {}
    for row in tree.getroot().iter(f"{NS}row"):
        r = int(row.attrib.get("r", 0))
        for c in row:
            ref = c.attrib.get("r", "")
            t = c.attrib.get("t", "")
            v = c.findtext(f"{NS}v") or ""
            if t == "s" and v.isdigit():
                v = ss.get(int(v), v)
            elif t == "str":
                pass
            elif t == "":
                pass
            col_letter = re.match(r"([A-Z]+)", ref).group(1) if ref else ""
            if col_letter:
                cells[(r, col_letter)] = v
    return cells


def _excel_serial_to_date(serial: float) -> pd.Timestamp:
    """Convert Excel serial date to pandas Timestamp (Excel epoch 1899-12-30)."""
    return pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(serial))


def _clean_series_name(raw: str) -> str:
    """Normalize series names. Replace standalone '0' separators with '_' (Excel artifact)."""
    s = re.sub(r"(?<=\D)0(?=\D)", "_", raw).replace("\n", " ").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_ ")


def _list_sheets(z: zipfile.ZipFile) -> list[tuple[str, str]]:
    rels: dict[str, str] = {}
    with z.open("xl/_rels/workbook.xml.rels") as f:
        tree = ET.parse(f)
    for rel in tree.getroot():
        rels[rel.attrib["Id"]] = rel.attrib["Target"]
    with z.open("xl/workbook.xml") as f:
        tree = ET.parse(f)
    out: list[tuple[str, str]] = []
    rid_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    for sh in tree.getroot().iter(f"{NS}sheet"):
        rid = sh.attrib.get(rid_attr)
        out.append((sh.attrib.get("name", ""), rels.get(rid, "")))
    return out


def extract_sheet(
    sheet_name: str,
    cells: dict[tuple[int, str], str],
    source_priority: int = 100,
) -> list[dict]:
    """Extract a single sheet to long-format rows."""
    # Identify columns with data (excluding col A which is dates)
    cols_with_header = set()
    for (r, c), v in cells.items():
        if r == 1 and c != "A" and v.strip():
            cols_with_header.add(c)

    # Get headers (row 1 = name, row 2 = unit, sometimes name continues row 2)
    headers: dict[str, dict[str, str]] = {}
    for c in cols_with_header:
        name = cells.get((1, c), "").strip()
        unit = cells.get((2, c), "").strip()
        if name in ("", "Índice", "Indice", "índice"):
            continue
        headers[c] = {"name": name, "unit": unit}

    # Determine date column (always A) and data range
    freq = SHEET_FREQ.get(sheet_name, DEFAULT_FREQ)

    rows = []
    for (r, c), v in cells.items():
        if r < 3:
            continue
        if c != "A":
            continue
        date_raw = v.strip()
        if not date_raw:
            continue
        try:
            serial = float(date_raw)
        except ValueError:
            continue
        if serial < 30000 or serial > 60000:  # sanity range 1982-2064
            continue
        date = _excel_serial_to_date(serial)
        if freq == "Q":
            date = (date + pd.offsets.QuarterEnd(0))
        elif freq == "S":
            pass
        else:
            date = date.replace(day=1)

        for col, hdr in headers.items():
            val_raw = cells.get((r, col), "").strip()
            if not val_raw:
                continue
            try:
                val = float(val_raw)
            except ValueError:
                continue
            name_clean = _clean_series_name(hdr["name"])
            series_id = f"{sheet_name}:{col}"
            rows.append({
                "source_file": "datos_informes_R.xlsx",
                "source_dataset": sheet_name,
                "source_priority": source_priority,
                "vintage": pd.Timestamp.today().normalize(),
                "sheet": sheet_name,
                "series_id": series_id,
                "series_name": name_clean,
                "canonical_series_name": name_clean.lower(),
                "unit": hdr["unit"],
                "freq": freq,
                "geo_level": "provincial",
                "date": date,
                "value": val,
                "is_missing_token": False,
                "missing_token": None,
                "is_error_token": False,
                "error_token": None,
                "is_formula_cached": False,
                "methodology_ref": None,
                "source_family": "datos_informes_local",
                "series_uid": f"datos_informes_R::{sheet_name}::{series_id}",
            })
    return rows


def extract_all() -> pd.DataFrame:
    """Extract all relevant sheets from datos_informes_R.xlsx."""
    if not XLSX_FILE.exists():
        raise FileNotFoundError(f"File not found: {XLSX_FILE}")

    with zipfile.ZipFile(XLSX_FILE) as z:
        ss = _load_shared_strings(z)
        sheets = _list_sheets(z)

        all_rows: list[dict] = []
        for name, target in sheets:
            if name in SKIP_SHEETS:
                continue
            path = "xl/" + target
            if path not in z.namelist():
                continue
            cells = _read_sheet(z, path, ss)
            try:
                rows = extract_sheet(name, cells)
            except Exception as e:
                logger.warning(f"Skipped sheet {name}: {e}")
                continue
            if rows:
                n_series = len({r["series_id"] for r in rows})
                logger.info(f"  {name:<25s} {len(rows):>5d} rows, {n_series:>3d} series")
                all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    return df


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    STAGED.mkdir(parents=True, exist_ok=True)

    df = extract_all()
    df.to_parquet(STAGED / "bem_pep_ce_series.parquet")
    df.to_csv(STAGED / "bem_pep_ce_series.csv", index=False)
    logger.info(f"Saved bem_pep_ce_series: {df.shape}")
    logger.info(f"  unique series: {df['series_uid'].nunique()}")
    logger.info(f"  date range: {df['date'].min()} → {df['date'].max()}")
    logger.info(f"  by freq: {df.groupby('freq').size().to_dict()}")


if __name__ == "__main__":
    run()
