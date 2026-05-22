"""Parse 13_1_09 (annual PGB) and 13_1_11 (sectoral shares).

Wide layout: sectors in rows, years in columns (C=2004 ... W=2024).

Outputs:
    data/analytics/target_pgb_annual.parquet  — annual PGB levels + log-diff (21 obs)
    data/analytics/pgb_sectoral_shares.parquet — sector % participation, avg 2004-2024
    data/analytics/imaef_block_weights_pgb.csv — block weights from PGB sectorial
"""
from __future__ import annotations

import logging
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
RAW      = ROOT_DIR / "data" / "raw" / "ipiec"
ANALYTICS = ROOT_DIR / "data" / "analytics"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

# --- 13_1_09 layout (values) and 13_1_11 layout (percentages) ---
# Row 4 (09) / Row 5 (11): year labels in cols C:W → 2004:2024
# Row 5 (09): PGB total at market prices
# Row 11 (09) / R12 (11): sector A
# Row 12 (09) / R13 (11): sector B
# ...etc. (offset of 1 row between the two files)

YEAR_ROW_09 = 4
PGB_TOTAL_ROW_09 = 5

SECTOR_ROWS_09: dict[str, int] = {
    "A": 11, "B": 12, "C": 13, "D": 14, "E": 15, "F": 16,
    "G": 20, "H": 21, "I": 22, "J": 23, "K": 24,
    "L": 25, "M": 26, "N": 27, "O": 28, "P": 29,
}

YEAR_ROW_11 = 5
SECTOR_ROWS_11: dict[str, int] = {
    "A": 12, "B": 13, "C": 14, "D": 15, "E": 16, "F": 17,
    "G": 21, "H": 22, "I": 23, "J": 24, "K": 25,
    "L": 26, "M": 27, "N": 28, "O": 29, "P": 30,
}

# Sector letter → IMAEF block
SECTOR_TO_BLOCK: dict[str, str] = {
    "A": "industria_hidrocarburos",   # agriculture/fishing
    "B": "industria_hidrocarburos",   # fishing
    "C": "industria_hidrocarburos",   # mining / hydrocarbons
    "D": "industria_hidrocarburos",   # manufacturing (electronics ZAL)
    "E": "industria_hidrocarburos",   # electricity/gas/water
    "F": "demanda_interna",           # construction
    "G": "demanda_interna",           # commerce
    "H": "turismo",                   # hotels and restaurants
    "I": "demanda_interna",           # transport
    "J": "demanda_interna",           # finance
    "K": "demanda_interna",           # real estate
    "L": "demanda_interna",           # public administration
    "M": "demanda_interna",           # education
    "N": "demanda_interna",           # health/social services
    "O": "demanda_interna",           # other services
    "P": "demanda_interna",           # domestic services
}


def _open_xlsx(folder: str):
    p = RAW / folder
    xlsxs = list(p.glob("*.xlsx"))
    if not xlsxs:
        raise FileNotFoundError(f"No xlsx in {p}")
    z = zipfile.ZipFile(xlsxs[0])
    ss: dict[int, str] = {}
    if "xl/sharedStrings.xml" in z.namelist():
        with z.open("xl/sharedStrings.xml") as f:
            tree = ET.parse(f)
        for i, si in enumerate(tree.getroot().iter(f"{NS}si")):
            ss[i] = "".join(t.text or "" for t in si.iter(f"{NS}t"))
    rels: dict[str, str] = {}
    with z.open("xl/_rels/workbook.xml.rels") as f:
        tree = ET.parse(f)
    for rel in tree.getroot():
        rels[rel.attrib["Id"]] = rel.attrib["Target"]
    with z.open("xl/workbook.xml") as f:
        tree = ET.parse(f)
    sheets = []
    rid_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    for sh in tree.getroot().iter(f"{NS}sheet"):
        rid = sh.attrib.get(rid_attr)
        sheets.append((sh.attrib.get("name", ""), rels.get(rid, "")))
    return z, ss, sheets


def _read_cells(z: zipfile.ZipFile, path: str, ss: dict) -> dict:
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
            m = re.match(r"([A-Z]+)", ref)
            if m:
                cells[(r, m.group(1))] = v
    return cells


def _get_main_sheet(sheets):
    for sname, target in sheets:
        if "ficha" not in sname.lower():
            return sname, target
    raise ValueError("No main sheet found")


def _parse_year_cols(cells: dict, year_row: int) -> dict[str, int]:
    """Return col_letter → year mapping for the annual layout."""
    col_to_year: dict[str, int] = {}
    for col in _col_range("C", "Z"):
        v = cells.get((year_row, col), "").strip().rstrip("*").strip()
        if not v:
            continue
        try:
            y = int(float(v))
            if 2000 <= y <= 2030:
                col_to_year[col] = y
        except ValueError:
            pass
    return col_to_year


def _col_range(start: str, end: str) -> list[str]:
    def to_n(s):
        n = 0
        for c in s:
            n = n * 26 + ord(c) - ord("A") + 1
        return n
    def to_s(n):
        s = ""
        while n:
            n, r = divmod(n - 1, 26)
            s = chr(65 + r) + s
        return s
    return [to_s(i) for i in range(to_n(start), to_n(end) + 1)]


def _extract_row_values(cells: dict, row: int, col_to_year: dict) -> dict[int, float]:
    """Extract year→value for a given data row."""
    result: dict[int, float] = {}
    for col, year in col_to_year.items():
        v = cells.get((row, col), "").strip().rstrip("*").strip()
        if not v or v in (".", "-", "..."):
            continue
        try:
            result[year] = float(v)
        except ValueError:
            pass
    return result


def extract_pgb_annual() -> pd.DataFrame:
    """Parse 13_1_09 → annual PGB total, 2004-2024."""
    z, ss, sheets = _open_xlsx("13_1_09")
    _, target = _get_main_sheet(sheets)
    cells = _read_cells(z, "xl/" + target, ss)
    z.close()

    col_to_year = _parse_year_cols(cells, YEAR_ROW_09)
    pgb_vals = _extract_row_values(cells, PGB_TOTAL_ROW_09, col_to_year)

    df = pd.DataFrame.from_dict(
        pgb_vals, orient="index", columns=["pgb_level"]
    ).sort_index()
    df.index = pd.to_datetime([f"{y}-01-01" for y in df.index])
    df.index.name = "date"
    df["pgb_growth"] = np.log(df["pgb_level"]).diff()

    logger.info(
        f"PGB annual: {len(df)} obs, {df.index.min().year}–{df.index.max().year}, "
        f"level {df['pgb_level'].min():.0f}–{df['pgb_level'].max():.0f} (miles $2004)"
    )
    return df


def extract_pgb_sectors_09() -> pd.DataFrame:
    """Parse 13_1_09 → sector values (miles de pesos 2004)."""
    z, ss, sheets = _open_xlsx("13_1_09")
    _, target = _get_main_sheet(sheets)
    cells = _read_cells(z, "xl/" + target, ss)
    z.close()

    col_to_year = _parse_year_cols(cells, YEAR_ROW_09)
    rows = []
    for sector, row in SECTOR_ROWS_09.items():
        vals = _extract_row_values(cells, row, col_to_year)
        for year, val in vals.items():
            rows.append({"sector": sector, "year": year, "value_k": val})
    return pd.DataFrame(rows)


def extract_sectoral_shares() -> pd.DataFrame:
    """Parse 13_1_11 → sector % participation, 2004-2024."""
    z, ss, sheets = _open_xlsx("13_1_11")
    _, target = _get_main_sheet(sheets)
    cells = _read_cells(z, "xl/" + target, ss)
    z.close()

    col_to_year = _parse_year_cols(cells, YEAR_ROW_11)
    rows = []
    for sector, row in SECTOR_ROWS_11.items():
        vals = _extract_row_values(cells, row, col_to_year)
        for year, pct in vals.items():
            rows.append({
                "sector": sector,
                "year": year,
                "share_pct": pct,
                "block": SECTOR_TO_BLOCK.get(sector, "unknown"),
            })
    return pd.DataFrame(rows)


def compute_block_weights(
    shares_df: pd.DataFrame,
    year_from: int = 2004,
    year_to: int = 2024,
) -> dict[str, float]:
    """Average sector shares → block weights (sum to 1)."""
    sub = shares_df[(shares_df["year"] >= year_from) & (shares_df["year"] <= year_to)]
    block_avg = (
        sub.groupby(["block", "sector"])["share_pct"]
        .mean()
        .groupby(level="block")
        .sum()
    )
    total = block_avg.sum()
    weights = (block_avg / total).to_dict()
    return weights


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ANALYTICS.mkdir(parents=True, exist_ok=True)

    pgb = extract_pgb_annual()
    pgb.to_parquet(ANALYTICS / "target_pgb_annual.parquet")
    pgb.to_csv(ANALYTICS / "target_pgb_annual.csv")
    logger.info(f"Saved target_pgb_annual: {len(pgb)} obs")

    shares = extract_sectoral_shares()
    shares.to_parquet(ANALYTICS / "pgb_sectoral_shares.parquet")
    shares.to_csv(ANALYTICS / "pgb_sectoral_shares.csv", index=False)
    logger.info(f"Saved pgb_sectoral_shares: {len(shares)} rows")

    weights = compute_block_weights(shares)
    logger.info("PGB sectoral block weights:")
    for blk, w in sorted(weights.items(), key=lambda x: -x[1]):
        logger.info(f"  {blk:<28s}  {w:.4f}  ({w*100:.1f}%)")

    pd.DataFrame(
        [{"block": b, "pgb_weight": w} for b, w in weights.items()]
    ).to_csv(ANALYTICS / "imaef_block_weights_pgb.csv", index=False)
    logger.info("Saved imaef_block_weights_pgb.csv")


if __name__ == "__main__":
    run()
