"""Targeted extractors for IPIEC datasets with heterogeneous layouts.

Each dataset gets a dedicated extractor that handles its specific layout
(year-column wide format, multi-sheet, header rows at variable positions,
Spanish month names, quarterly frequency, etc.).

Datasets covered:
  - 13_2_01: Recaudación impositiva mensual (IIBB + 9 conceptos)
  - 14_5_03: Pasajeros aéreos por aeropuerto (Ushuaia + Río Grande)
  - 14_2_01: Producción petróleo + gas mensual
  - 15_3_01: Energía eléctrica por tipo de usuario (Total + 3 ciudades)
  - 14_3_03: Producción industrial fueguina (electrónica + 4 industrias)
  - 16_1_01: Pernoctaciones, viajeros, estadía promedio
  - 16_1_03: Crucerismo (recaladas + cruceristas por modalidad)
  - 14_4_01: Permisos de edificación + superficie
  - 14_5_02: Patentamiento automotores
  - 21_1_01: Remuneración promedio trabajadores registrados
  - 14_3_01: Personal en establecimientos industriales
  - 14_3_02: Establecimientos industriales por rama
  - 16_3_01: Tasa de ocupación hotelera (TOH/TOP)
  [NEW v2]
  - 16_1_04: Visitas Parque Nacional TDF (mensual, 2015→)
  - 14_7_01: Depósitos bancarios por trimestre (1992→)
  - 14_7_02: Préstamos bancarios por trimestre (1992→)
  - 13_3_01: Exportaciones por grandes rubros (mensual, 1988→)
  - 13_3_05: Importaciones totales provinciales (mensual, 1999→)
  - 14_1_05: Ganado sacrificado por especie (mensual, 1980→)
  [NEW v3]
  - 14_1_12: Pesca marítima, desembarques por mes (mensual, 1990→)
  - 14_5_02: Patentamiento automotores (mensual, 2014→ — corrige extractor anual)
  - 15_3_02: Ventas de naftas y gas oil (mensual)
    - 13_2_04: Ejecución del gasto público por objeto (anual, 2014→)
    - 13_2_09: Gastos por clasificación económica — corriente vs capital (anual, 2018→)
    - 16_4_01: Producto Bruto Directo Turístico / CST (anual, 2017→)
    - 13_1_15: Deflactor implícito del PGB (anual, 2004→, sectores A-P)

Output: data/staged/ipiec_targeted_series.parquet (canonical schema).
"""
from __future__ import annotations

import logging
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
RAW      = ROOT_DIR / "data" / "raw" / "ipiec"
STAGED   = ROOT_DIR / "data" / "staged"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

SPANISH_MONTHS = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9,
    "octubre": 10, "noviembre": 11, "diciembre": 12,
    "ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6,
    "jul": 7, "ago": 8, "sep": 9, "set": 9, "oct": 10, "nov": 11, "dic": 12,
}


# ---------- low-level reading helpers ----------

def _load_shared_strings(z: zipfile.ZipFile) -> dict[int, str]:
    ss: dict[int, str] = {}
    if "xl/sharedStrings.xml" not in z.namelist():
        return ss
    with z.open("xl/sharedStrings.xml") as f:
        tree = ET.parse(f)
    for i, si in enumerate(tree.getroot().iter(f"{NS}si")):
        ss[i] = "".join(t.text or "" for t in si.iter(f"{NS}t"))
    return ss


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


def _read_sheet_cells(z: zipfile.ZipFile, path: str, ss: dict[int, str]) -> dict[tuple[int, str], str]:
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


def _open_dataset(folder: str) -> tuple[zipfile.ZipFile, dict[int, str], list[tuple[str, str]]]:
    """Open the first .xlsx in folder."""
    p = RAW / folder
    xlsxs = list(p.glob("*.xlsx"))
    if not xlsxs:
        raise FileNotFoundError(f"No xlsx in {p}")
    z = zipfile.ZipFile(xlsxs[0])
    ss = _load_shared_strings(z)
    sheets = _list_sheets(z)
    return z, ss, sheets


def _col_letter_range(start: str, end: str) -> list[str]:
    """Generate Excel column letters from start to end inclusive."""
    def col_to_num(s):
        n = 0
        for c in s:
            n = n * 26 + ord(c) - ord("A") + 1
        return n
    def num_to_col(n):
        s = ""
        while n:
            n, r = divmod(n - 1, 26)
            s = chr(65 + r) + s
        return s
    return [num_to_col(i) for i in range(col_to_num(start), col_to_num(end) + 1)]


def _parse_date_year_month(year_val: str, month_val: str) -> pd.Timestamp | None:
    """Parse year+month into a Timestamp. Handles Spanish month names."""
    try:
        year = int(float(year_val.strip())) if year_val.strip() else None
    except (ValueError, TypeError):
        return None
    if year is None or year < 1990 or year > 2100:
        return None
    month_clean = month_val.strip().lower().rstrip(".")
    month_clean = re.sub(r"\s+", "", month_clean)
    if month_clean in SPANISH_MONTHS:
        month = SPANISH_MONTHS[month_clean]
    else:
        try:
            month = int(float(month_clean))
        except (ValueError, TypeError):
            return None
    if month < 1 or month > 12:
        return None
    return pd.Timestamp(year=year, month=month, day=1)


def _build_canonical_row(
    *, source_dataset: str, sheet: str, series_id: str, name: str,
    unit: str, freq: str, geo_level: str, date: pd.Timestamp, value: float,
) -> dict:
    return {
        "source_file": f"{source_dataset}.xlsx",
        "source_dataset": source_dataset,
        "source_priority": 300,
        "vintage": pd.Timestamp.today().normalize(),
        "sheet": sheet,
        "series_id": series_id,
        "series_name": name,
        "canonical_series_name": name.lower(),
        "unit": unit,
        "freq": freq,
        "geo_level": geo_level,
        "date": date,
        "value": float(value),
        "is_missing_token": False,
        "missing_token": None,
        "is_error_token": False,
        "error_token": None,
        "is_formula_cached": False,
        "methodology_ref": None,
        "source_family": "ipiec_portal",
        "series_uid": f"{source_dataset}::{sheet}::{series_id}",
    }


# ---------- Pattern A: year-col + month-col + values ----------

def _extract_year_month_table(
    cells: dict, *, source_dataset: str, sheet: str, geo_level: str,
    headers: dict[str, dict],  # col_letter -> {"name":..., "unit":...}
    year_col: str, month_col: str, data_start_row: int, data_end_row: int = 5000,
) -> list[dict]:
    rows = []
    for r in range(data_start_row, data_end_row + 1):
        y = cells.get((r, year_col), "")
        m = cells.get((r, month_col), "")
        if not y.strip() and not m.strip():
            continue
        # Skip "Total" rows and "totales anuales"
        if re.search(r"total", (y + " " + m), re.IGNORECASE):
            continue
        # Year sometimes only set on first month row, then blank
        if not y.strip():
            # Find last year above this row
            for prev_r in range(r - 1, data_start_row - 1, -1):
                prev_y = cells.get((prev_r, year_col), "")
                if prev_y.strip() and not re.search(r"total", prev_y, re.IGNORECASE):
                    y = prev_y
                    break
        date = _parse_date_year_month(y, m)
        if date is None:
            continue
        for col, hdr in headers.items():
            v = cells.get((r, col), "").strip()
            if not v or v in ("...", "-", ".", "///"):
                continue
            try:
                val = float(v)
            except ValueError:
                continue
            rows.append(_build_canonical_row(
                source_dataset=source_dataset, sheet=sheet,
                series_id=f"{sheet}:{col}", name=hdr["name"], unit=hdr["unit"],
                freq="M", geo_level=geo_level, date=date, value=val,
            ))
    return rows


# ---------- Pattern B: stacked year/month in a single column ----------

def _extract_stacked_year_month(
    cells: dict, *, source_dataset: str, sheet: str, geo_level: str,
    headers: dict[str, dict],  # col_letter -> {"name":..., "unit":...}
    period_col: str, data_start_row: int, data_end_row: int = 5000,
) -> list[dict]:
    """Extract tables where col_A holds a year on one row, then 12 month rows.

    Used by IPIEC files like 14_1_12 (pesca por mes) and 14_5_02 (patentamientos):
    a row with just a year is the annual total (skipped); the following rows
    carry Spanish month names and the monthly values.
    """
    rows = []
    current_year: int | None = None
    for r in range(data_start_row, data_end_row + 1):
        label = cells.get((r, period_col), "").strip()
        if not label:
            continue
        # Year row? (annual total — record the year, skip the values)
        try:
            y = int(float(label))
            if 1980 <= y <= 2100:
                current_year = y
                continue
        except ValueError:
            pass
        # Month row?
        m_clean = re.sub(r"\s+", "", label.lower()).rstrip(".")
        if m_clean not in SPANISH_MONTHS or current_year is None:
            continue
        month = SPANISH_MONTHS[m_clean]
        date = pd.Timestamp(year=current_year, month=month, day=1)
        for col, hdr in headers.items():
            v = cells.get((r, col), "").strip()
            if not v or v in ("...", "-", ".", "///", "s", "S"):
                continue
            try:
                val = float(v)
            except ValueError:
                continue
            rows.append(_build_canonical_row(
                source_dataset=source_dataset, sheet=sheet,
                series_id=hdr["name"], name=hdr["name"], unit=hdr["unit"],
                freq="M", geo_level=geo_level, date=date, value=val,
            ))
    return rows


# ---------- Pattern C: wide annual (years across columns) ----------

def _extract_wide_annual(
    cells: dict, *, source_dataset: str, sheet: str, geo_level: str,
    year_header_row: int, year_col_start: str, year_col_end: str,
    row_specs: list[dict],  # [{"row":int, "name":str, "unit":str, "label_col":str}]
) -> list[dict]:
    """Extract wide annual tables: years in a header row, categories in rows.

    row_specs maps a fixed sheet row to an output series. Annual observations
    are tagged at the year's December (consistent with annual PGB convention).
    """
    year_map: dict[str, int] = {}
    for col in _col_letter_range(year_col_start, year_col_end):
        v = cells.get((year_header_row, col), "").strip()
        try:
            y = int(float(v))
            if 1990 <= y <= 2100:
                year_map[col] = y
        except (ValueError, TypeError):
            continue
    rows = []
    for spec in row_specs:
        r = spec["row"]
        for col, year in year_map.items():
            v = cells.get((r, col), "").strip()
            if not v or v in ("...", "-", ".", "///"):
                continue
            try:
                val = float(v)
            except ValueError:
                continue
            rows.append(_build_canonical_row(
                source_dataset=source_dataset, sheet=sheet,
                series_id=spec["name"], name=spec["name"], unit=spec["unit"],
                freq="A", geo_level=geo_level,
                date=pd.Timestamp(year=year, month=12, day=1), value=val,
            ))
    return rows


# ---------- Dataset-specific extractors ----------

def extract_13_2_01(z, ss, sheets) -> list[dict]:
    """Recaudación impositiva mensual (IIBB + 9 conceptos)."""
    rows = []
    for sname, target in sheets:
        if sname != "13_2_01":
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Headers: row 5 = main columns, row 6 = sub-columns for Derechos/Fondos
        # Data: from row 8 (after "pesos" unit row 7)
        headers = {
            "C": {"name": "recaudacion_total", "unit": "pesos"},
            "D": {"name": "iibb_local", "unit": "pesos"},
            "E": {"name": "iibb_simplificado", "unit": "pesos"},
            "F": {"name": "ingresos_tributarios", "unit": "pesos"},
            "G": {"name": "convenio_multilateral", "unit": "pesos"},
            "H": {"name": "impuesto_sellos", "unit": "pesos"},
            "I": {"name": "impuesto_inmobiliario_rural", "unit": "pesos"},
            "J": {"name": "regalias", "unit": "pesos"},
            "K": {"name": "derechos_total", "unit": "pesos"},
            "P": {"name": "fondos_total", "unit": "pesos"},
            "U": {"name": "otros_ingresos", "unit": "pesos"},
        }
        rows.extend(_extract_year_month_table(
            cells, source_dataset="13_2_01", sheet=sname, geo_level="provincial",
            headers=headers, year_col="A", month_col="B", data_start_row=8,
        ))
    return rows


def extract_14_5_03(z, ss, sheets) -> list[dict]:
    """Pasajeros aéreos por aeropuerto. Use sheet '2001 en adelante'."""
    rows = []
    for sname, target in sheets:
        if "2001" not in sname:
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "C": {"name": "aereo_total_desembarcados", "unit": "personas"},
            "D": {"name": "aereo_total_embarcados", "unit": "personas"},
            "F": {"name": "aereo_ushuaia_desembarcados", "unit": "personas"},
            "G": {"name": "aereo_ushuaia_embarcados", "unit": "personas"},
            "I": {"name": "aereo_riogrande_desembarcados", "unit": "personas"},
            "J": {"name": "aereo_riogrande_embarcados", "unit": "personas"},
        }
        rows.extend(_extract_year_month_table(
            cells, source_dataset="14_5_03", sheet="aereo_mensual",
            geo_level="provincial", headers=headers,
            year_col="A", month_col="B", data_start_row=6,
        ))
    return rows


def extract_15_3_01(z, ss, sheets) -> list[dict]:
    """Energía eléctrica consumida por tipo de usuario (Total/USH/RG/TOL)."""
    rows = []
    geo_map = {"Total TDF": "provincial", "Ushuaia": "ushuaia", "Río Grande": "rio_grande", "Tolhuin": "tolhuin"}
    for sname, target in sheets:
        if sname not in geo_map:
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        geo = geo_map[sname]
        prefix = {"provincial": "elec_tot", "ushuaia": "elec_ush", "rio_grande": "elec_rg", "tolhuin": "elec_tol"}[geo]
        headers = {
            "C": {"name": f"{prefix}_total", "unit": "kWh"},
            "D": {"name": f"{prefix}_grandes_demandas", "unit": "kWh"},
            "E": {"name": f"{prefix}_medianas_demandas", "unit": "kWh"},
            "F": {"name": f"{prefix}_residencial", "unit": "kWh"},
            "G": {"name": f"{prefix}_uso_general", "unit": "kWh"},
            "H": {"name": f"{prefix}_alumbrado_publico", "unit": "kWh"},
        }
        rows.extend(_extract_year_month_table(
            cells, source_dataset="15_3_01", sheet=sname, geo_level=geo,
            headers=headers, year_col="A", month_col="B", data_start_row=7,
        ))
    return rows


def extract_14_3_03(z, ss, sheets) -> list[dict]:
    """Producción industrial fueguina por sector."""
    rows = []
    for sname, target in sheets:
        if sname in ("Indice", "Ficha Tecnica"):
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Read header from row 3-4
        sector = sname.lower().replace(" ", "_")
        # Just take "Total" (col C usually). Layout varies per sheet.
        # Hardcoded for each known sheet
        if sector == "electronica":
            headers = {
                "C": {"name": "ind_electronica_total", "unit": "unidades"},
                "L": {"name": "ind_electronica_celulares", "unit": "unidades"},
                "U": {"name": "ind_electronica_televisores", "unit": "unidades"},
                "D": {"name": "ind_electronica_acondaire", "unit": "unidades"},
            }
        elif sector == "pesquera":
            headers = {"C": {"name": "ind_pesca_total", "unit": "kilos"}}
        elif sector == "plastica":
            headers = {
                "C": {"name": "ind_plastica_total_kg", "unit": "kilos"},
                "G": {"name": "ind_plastica_total_u", "unit": "unidades"},
            }
        elif sector == "textil":
            headers = {"C": {"name": "ind_textil_total", "unit": "kilos"}}
        elif sector == "confeccionista":
            headers = {"C": {"name": "ind_confecc_total", "unit": "unidades"}}
        else:
            continue
        rows.extend(_extract_year_month_table(
            cells, source_dataset="14_3_03", sheet=sname, geo_level="provincial",
            headers=headers, year_col="A", month_col="B", data_start_row=7,
        ))
    return rows


def extract_14_2_01(z, ss, sheets) -> list[dict]:
    """Producción petróleo + gas. WIDE format: years across columns, months down rows."""
    rows = []
    for sname, target in sheets:
        if sname == "Ficha Tecnica":
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Row 3: year labels in cols B, D, F, ... (every 2nd col)
        # Row 4: "Petróleo" / "Gas" labels (same pattern)
        # Row 5: units (m3 / Mm3)
        # Row 7+: "Total Anual" row 7, then months
        # We want monthly data: rows 8-19 (12 months)
        year_cols: dict[int, tuple[str, str]] = {}  # year -> (petroleo_col, gas_col)
        all_letters = _col_letter_range("A", "BH")
        for i, col_letter in enumerate(all_letters):
            yv = cells.get((3, col_letter), "").strip()
            if not yv:
                continue
            try:
                y = int(float(yv))
            except ValueError:
                continue
            # Petróleo is at this col (row 4 label), Gas is at the next col
            petro_col = col_letter
            gas_col = all_letters[i + 1] if i + 1 < len(all_letters) else ""
            year_cols[y] = (petro_col, gas_col)

        # Now extract monthly data: rows 8-19 are months 1-12
        # Get month name from col A
        for r in range(8, 20):
            m_label = cells.get((r, "A"), "").strip().lower()
            if not m_label:
                continue
            if "total" in m_label:
                continue
            # Convert to month number
            m_clean = re.sub(r"\s+", "", m_label).rstrip(".")
            if m_clean in SPANISH_MONTHS:
                month = SPANISH_MONTHS[m_clean]
            else:
                continue
            for year, (p_col, g_col) in year_cols.items():
                if p_col:
                    v = cells.get((r, p_col), "").strip()
                    if v and v not in (".", "-", "..."):
                        try:
                            val = float(v)
                            date = pd.Timestamp(year=year, month=month, day=1)
                            rows.append(_build_canonical_row(
                                source_dataset="14_2_01", sheet="petroleo_gas",
                                series_id=f"petroleo:{year}", name="petroleo_crudo",
                                unit="m3", freq="M", geo_level="provincial",
                                date=date, value=val,
                            ))
                        except ValueError:
                            pass
                if g_col:
                    v = cells.get((r, g_col), "").strip()
                    if v and v not in (".", "-", "..."):
                        try:
                            val = float(v)
                            date = pd.Timestamp(year=year, month=month, day=1)
                            rows.append(_build_canonical_row(
                                source_dataset="14_2_01", sheet="petroleo_gas",
                                series_id=f"gas:{year}", name="gas_natural",
                                unit="Mm3", freq="M", geo_level="provincial",
                                date=date, value=val,
                            ))
                        except ValueError:
                            pass
        break  # only need first sheet
    # Collapse: same name+date repeated under different series_id, take one per (name,date)
    seen = set()
    deduped = []
    for r in rows:
        key = (r["series_name"], r["date"])
        if key in seen:
            continue
        seen.add(key)
        r["series_id"] = r["series_name"]
        r["series_uid"] = f"14_2_01::petroleo_gas::{r['series_name']}"
        deduped.append(r)
    return deduped


def extract_16_1_01(z, ss, sheets) -> list[dict]:
    """Pernoctaciones, viajeros, estadía promedio Ushuaia/Río Grande.

    Three monthly periods with different schemas. We extract the most consistent:
    Total pernoctaciones + total viajeros Ushuaia from each.
    """
    rows = []
    for sname, target in sheets:
        if "por mes" not in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # All these sheets have Año/Mes in cols A/B starting at row 8
        # We extract "Total" pernoctaciones+viajeros Ushuaia (col C/D for 2004-2011, C/H for 2012-2023)
        if "2004" in sname:
            headers = {
                "C": {"name": "pernoctaciones_total_ush", "unit": "personas"},
                "G": {"name": "viajeros_total_ush", "unit": "personas"},
                "D": {"name": "pernoctaciones_residentes_ush", "unit": "personas"},
                "E": {"name": "pernoctaciones_no_residentes_ush", "unit": "personas"},
            }
        elif "2012" in sname:
            headers = {
                "C": {"name": "pernoctaciones_total_ush", "unit": "personas"},
                "E": {"name": "pernoctaciones_residentes_ush", "unit": "personas"},
                "F": {"name": "pernoctaciones_no_residentes_ush", "unit": "personas"},
                "H": {"name": "viajeros_total_ush", "unit": "personas"},
            }
        elif "2024" in sname:
            headers = {
                "C": {"name": "pernoctaciones_total_ush", "unit": "personas"},
                "D": {"name": "pernoctaciones_no_residentes_ush", "unit": "personas"},
                "H": {"name": "viajeros_total_ush", "unit": "personas"},
            }
        else:
            continue
        rows.extend(_extract_year_month_table(
            cells, source_dataset="16_1_01", sheet=sname.replace(" ", "_"),
            geo_level="ushuaia", headers=headers,
            year_col="A", month_col="B", data_start_row=8,
        ))
    # Dedupe across the 3 sheets (later periods take precedence — already in order)
    seen = set()
    out = []
    for r in reversed(rows):  # latest sheet first to win
        key = (r["series_name"], r["date"])
        if key in seen:
            continue
        seen.add(key)
        r["series_id"] = r["series_name"]
        r["series_uid"] = f"16_1_01::pernoctaciones::{r['series_name']}"
        r["sheet"] = "pernoctaciones"
        out.append(r)
    return out


def extract_16_1_03(z, ss, sheets) -> list[dict]:
    """Crucerismo - recaladas y cruceristas. Data is per temporada (oct-mar)."""
    rows = []
    for sname, target in sheets:
        if "Ficha" in sname or sname == "Indice":
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Row 6+: "Temporada 2015/2016" in col A
        for r in range(6, 50):
            label = cells.get((r, "A"), "").strip()
            if not label or "temporada" not in label.lower():
                continue
            # Extract end year of season (e.g. "Temporada 2015/2016" → 2016)
            m = re.search(r"(\d{4})\s*[/\-]\s*(\d{4})", label)
            if not m:
                continue
            end_year = int(m.group(2))
            # Season ends in April; we tag as the season-end month (April)
            date = pd.Timestamp(year=end_year, month=4, day=1)
            for col, name in [
                ("C", "cruceristas_recaladas_total"),
                ("D", "cruceristas_recaladas_antartico"),
                ("E", "cruceristas_recaladas_regional"),
                ("F", "cruceristas_recaladas_internacional"),
                ("H", "cruceristas_total"),
                ("I", "cruceristas_antartico"),
                ("J", "cruceristas_regional"),
                ("K", "cruceristas_internacional"),
            ]:
                v = cells.get((r, col), "").strip()
                if not v or v in (".", "-"):
                    continue
                try:
                    val = float(v)
                except ValueError:
                    continue
                rows.append(_build_canonical_row(
                    source_dataset="16_1_03", sheet="crucerismo_temporada",
                    series_id=name, name=name, unit="personas",
                    freq="A", geo_level="ushuaia", date=date, value=val,
                ))
        break
    return rows


def extract_14_4_01(z, ss, sheets) -> list[dict]:
    """Permisos de edificación. Pick the monthly sheet."""
    rows = []
    for sname, target in sheets:
        if sname not in ("Datos mensuales", "por mes", "datos mensuales"):
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Layout varies; try common columns: Total permisos + Total m²
        headers = {
            "C": {"name": "permisos_total", "unit": "cantidad"},
            "D": {"name": "permisos_superficie_m2", "unit": "m2"},
        }
        rows.extend(_extract_year_month_table(
            cells, source_dataset="14_4_01", sheet="edificacion_mensual",
            geo_level="provincial", headers=headers,
            year_col="A", month_col="B", data_start_row=6,
        ))
        break
    return rows


def extract_14_5_02(z, ss, sheets) -> list[dict]:
    """Patentamiento automotores (Cuadro 1, total provincial).

    Layout: col A stacks a year row then 12 month rows. Monthly from 2014.
    Col B = inscripciones autos TDF, F = motovehículos TDF, K = transferencias autos.
    """
    rows = []
    for sname, target in sheets:
        if "cuadro 1" not in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "B": {"name": "patentamiento_autos", "unit": "cantidad"},
            "F": {"name": "patentamiento_motos", "unit": "cantidad"},
            "K": {"name": "transferencia_autos", "unit": "cantidad"},
        }
        rows.extend(_extract_stacked_year_month(
            cells, source_dataset="14_5_02", sheet="patentamiento_mensual",
            geo_level="provincial", headers=headers,
            period_col="A", data_start_row=7,
        ))
        break
    return rows


def extract_14_1_12(z, ss, sheets) -> list[dict]:
    """Pesca marítima. Desembarques por mes (toneladas). Monthly from 1990.

    Layout: col A stacks a year row then 12 month rows.
    Col C = total desembarques, E = puerto Ushuaia, F = puerto Almanza.
    """
    rows = []
    for sname, target in sheets:
        if "ficha" in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "C": {"name": "pesca_desembarques_total", "unit": "toneladas"},
            "E": {"name": "pesca_desembarques_ushuaia", "unit": "toneladas"},
        }
        rows.extend(_extract_stacked_year_month(
            cells, source_dataset="14_1_12", sheet="pesca_desembarques",
            geo_level="provincial", headers=headers,
            period_col="A", data_start_row=7,
        ))
        break
    return rows


def extract_15_3_02(z, ss, sheets) -> list[dict]:
    """Ventas al mercado de naftas y gas oil (m3). Monthly.

    Layout: col A holds Excel serial dates; data starts row 6.
    Col B = total, D = naftas, E = gas oil.
    """
    rows = []
    epoch = pd.Timestamp("1899-12-30")
    for sname, target in sheets:
        if "ficha" in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "B": {"name": "combustibles_total", "unit": "m3"},
            "D": {"name": "combustibles_naftas", "unit": "m3"},
            "E": {"name": "combustibles_gasoil", "unit": "m3"},
        }
        for r in range(6, 5000):
            a = cells.get((r, "A"), "").strip()
            if not a:
                continue
            try:
                serial = float(a)
            except ValueError:
                continue
            if serial < 30000 or serial > 80000:
                continue
            date = (epoch + pd.Timedelta(days=int(serial))).replace(day=1)
            for col, hdr in headers.items():
                v = cells.get((r, col), "").strip()
                if not v or v in ("...", "-", "."):
                    continue
                try:
                    val = float(v)
                except ValueError:
                    continue
                rows.append(_build_canonical_row(
                    source_dataset="15_3_02", sheet="combustibles",
                    series_id=hdr["name"], name=hdr["name"], unit=hdr["unit"],
                    freq="M", geo_level="provincial", date=date, value=val,
                ))
        break
    return rows


def extract_13_2_04(z, ss, sheets) -> list[dict]:
    """Ejecución presupuestaria del gasto por objeto. Annual, 2014→.

    Wide layout: years in row 3 (cols B-L), gasto categories in col A rows 5-12.
    Extracts gasto en personal + total provincial spending (sum of 8 categories).
    """
    rows = []
    for sname, target in sheets:
        if "ficha" in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Gastos en Personal is row 5
        rows.extend(_extract_wide_annual(
            cells, source_dataset="13_2_04", sheet="gasto_publico",
            geo_level="provincial", year_header_row=3,
            year_col_start="B", year_col_end="L",
            row_specs=[{"row": 5, "name": "gasto_personal", "unit": "miles_pesos"}],
        ))
        # Total = sum of category rows 5-12
        year_map = {}
        for col in _col_letter_range("B", "L"):
            v = cells.get((3, col), "").strip()
            try:
                y = int(float(v))
                if 1990 <= y <= 2100:
                    year_map[col] = y
            except (ValueError, TypeError):
                continue
        for col, year in year_map.items():
            total = 0.0
            n_ok = 0
            for r in range(5, 13):
                v = cells.get((r, col), "").strip()
                try:
                    total += float(v)
                    n_ok += 1
                except (ValueError, TypeError):
                    continue
            if n_ok >= 6:
                rows.append(_build_canonical_row(
                    source_dataset="13_2_04", sheet="gasto_publico",
                    series_id="gasto_publico_total", name="gasto_publico_total",
                    unit="miles_pesos", freq="A", geo_level="provincial",
                    date=pd.Timestamp(year=year, month=12, day=1), value=total,
                ))
        break
    return rows


def extract_16_4_01(z, ss, sheets) -> list[dict]:
    """Producto Bruto Geográfico Directo Turístico (PBGDT). Annual, 2017→.

    Wide layout: years in row 3 (cols C-I), the PBGDT total in row 4.
    Used to compute the tourism block weight from the Cuenta Satélite de Turismo.
    """
    rows = []
    for sname, target in sheets:
        if "ficha" in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        rows.extend(_extract_wide_annual(
            cells, source_dataset="16_4_01", sheet="cst_pbgdt",
            geo_level="provincial", year_header_row=3,
            year_col_start="C", year_col_end="I",
            row_specs=[{"row": 4, "name": "pbg_turistico_directo", "unit": "miles_pesos"}],
        ))
        break
    return rows


def extract_21_1_01(z, ss, sheets) -> list[dict]:
    """Remuneración promedio trabajadores registrados sector privado.

    WIDE layout: row 3 has Excel serial dates as col headers (one per month).
    Each subsequent row is a sector (A, B, C... letter codes are top-level).
    We extract top-level letter sectors only to keep the panel manageable.
    """
    rows = []
    target_sheet = None
    for sname, target in sheets:
        if sname == "21_1_01":
            target_sheet = target
            break
    if not target_sheet:
        return rows
    cells = _read_sheet_cells(z, "xl/" + target_sheet, ss)

    # Read month columns from row 3 (Excel serial dates)
    month_cols: list[tuple[str, pd.Timestamp]] = []
    for col_letter in _col_letter_range("C", "ZZ"):
        v = cells.get((3, col_letter), "").strip()
        if not v:
            break
        try:
            serial = float(v)
            if serial < 30000 or serial > 60000:
                continue
            date = pd.Timestamp("1899-12-30") + pd.Timedelta(days=serial)
            date = date.replace(day=1)
            month_cols.append((col_letter, date))
        except ValueError:
            break

    # Sector rows: col A has letter (top-level) or numeric (subsector)
    LETTERS = set("ABCDEFGHIJKLMNOPQ")
    for r in range(4, 200):
        code = cells.get((r, "A"), "").strip()
        desc = cells.get((r, "B"), "").strip()
        if code not in LETTERS:
            continue
        # Extract values across month_cols
        sector_label = f"salario_sector_{code.lower()}"
        for col, date in month_cols:
            v = cells.get((r, col), "").strip()
            if not v or v in ("...", "-", "."):
                continue
            try:
                val = float(v)
                if val == 0:
                    continue
            except ValueError:
                continue
            rows.append(_build_canonical_row(
                source_dataset="21_1_01", sheet="remuneracion",
                series_id=sector_label, name=sector_label,
                unit="pesos", freq="M", geo_level="provincial",
                date=date, value=val,
            ))
    return rows


def extract_14_3_01(z, ss, sheets) -> list[dict]:
    """Personal en establecimientos industriales por rama.

    Single sheet: year in A, month in B, sectors in C-H.
    C=Confeccionistas, D=Electrónicas, E=Plásticas, F=Textiles, G=Pesqueras, H=Otras
    """
    rows = []
    for sname, target in sheets:
        if sname == "Ficha Tecnica" or "ficha" in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "C": {"name": "ind_personal_confeccionista", "unit": "personas"},
            "D": {"name": "ind_personal_electronica", "unit": "personas"},
            "E": {"name": "ind_personal_plastica", "unit": "personas"},
            "F": {"name": "ind_personal_textil", "unit": "personas"},
            "G": {"name": "ind_personal_pesquera", "unit": "personas"},
        }
        rows.extend(_extract_year_month_table(
            cells, source_dataset="14_3_01", sheet="personal_industrial",
            geo_level="provincial", headers=headers,
            year_col="A", month_col="B", data_start_row=4,
        ))
        break
    return rows


def extract_14_3_02(z, ss, sheets) -> list[dict]:
    """Establecimientos industriales por rama.

    Single sheet: year in A, month in B, sectors in C-H.
    C=Confeccionistas, D=Electrónicas, E=Plásticas, F=Textiles, G=Pesqueras, H=Mecánica
    """
    rows = []
    for sname, target in sheets:
        if sname == "Ficha Tecnica" or "ficha" in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "C": {"name": "ind_estab_confeccionista", "unit": "establecimientos"},
            "D": {"name": "ind_estab_electronica", "unit": "establecimientos"},
            "E": {"name": "ind_estab_plastica", "unit": "establecimientos"},
            "F": {"name": "ind_estab_textil", "unit": "establecimientos"},
            "G": {"name": "ind_estab_pesquera", "unit": "establecimientos"},
        }
        rows.extend(_extract_year_month_table(
            cells, source_dataset="14_3_02", sheet="estab_industrial",
            geo_level="provincial", headers=headers,
            year_col="A", month_col="B", data_start_row=4,
        ))
        break
    return rows


def extract_16_3_01(z, ss, sheets) -> list[dict]:
    """Tasa de ocupación hotelera Ushuaia (TOH%, TOP%, hab, plazas).

    Two monthly sheets: 'por mes 2004-2011' and 'por mes 2012-2026'.
    Need dedup across the overlap.
    """
    rows = []
    for sname, target in sheets:
        if "por mes" not in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Layout: Año/Mes in A/B from row 8
        # C=Hab Disponibles, D=Hab Ocupadas, E=TOH%, G=Plazas Disp, H=Plazas Ocup, I=TOP%
        headers = {
            "C": {"name": "hab_disp_ush", "unit": "habitaciones"},
            "D": {"name": "hab_ocu_ush", "unit": "habitaciones"},
            "E": {"name": "toh_ushuaia", "unit": "porcentaje"},
            "G": {"name": "plazas_disp_ush", "unit": "plazas"},
            "H": {"name": "plazas_ocu_ush", "unit": "plazas"},
            "I": {"name": "top_ushuaia", "unit": "porcentaje"},
        }
        rows.extend(_extract_year_month_table(
            cells, source_dataset="16_3_01", sheet=sname.replace(" ", "_"),
            geo_level="ushuaia", headers=headers,
            year_col="A", month_col="B", data_start_row=8,
        ))
    # Dedup: later sheet wins
    seen = set()
    out = []
    for r in reversed(rows):
        key = (r["series_name"], r["date"])
        if key in seen:
            continue
        seen.add(key)
        r["series_id"] = r["series_name"]
        r["series_uid"] = f"16_3_01::ocupacion_hotelera::{r['series_name']}"
        r["sheet"] = "ocupacion_hotelera"
        out.append(r)
    return out


def extract_16_1_04(z, ss, sheets) -> list[dict]:
    """Visitas Parque Nacional TDF. Pattern A (year/month). 2015→.

    Layout: year in col A, month name in col B, data starts row 6.
    Col C = total visits, col E = residentes, col F = no residentes.
    """
    rows = []
    for sname, target in sheets:
        if "ficha" in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "C": {"name": "visitas_parque_total", "unit": "personas"},
            "E": {"name": "visitas_parque_residentes", "unit": "personas"},
            "F": {"name": "visitas_parque_no_residentes", "unit": "personas"},
        }
        rows.extend(_extract_year_month_table(
            cells, source_dataset="16_1_04", sheet="parque_nacional",
            geo_level="provincial", headers=headers,
            year_col="A", month_col="B", data_start_row=6,
        ))
        break
    return rows


def _parse_quarter_label(label: str) -> int | None:
    """Convert 'Trimestre I/II/III/IV' to end-of-quarter month number."""
    mapping = {"i": 3, "ii": 6, "iii": 9, "iv": 12}
    m = re.search(r"trimestre\s+(i{1,3}v?)", label, re.IGNORECASE)
    if m:
        return mapping.get(m.group(1).lower())
    return None


def _extract_quarter_table(
    cells: dict, *, source_dataset: str, sheet: str, geo_level: str,
    headers: dict[str, dict],
    year_col: str, quarter_col: str, data_start_row: int, data_end_row: int = 5000,
) -> list[dict]:
    """Extract quarterly data where col_A=year (propagated), col_B=Trimestre I/II/III/IV."""
    rows = []
    last_year = None
    for r in range(data_start_row, data_end_row + 1):
        y_raw = cells.get((r, year_col), "").strip()
        q_raw = cells.get((r, quarter_col), "").strip()
        if not y_raw and not q_raw:
            continue
        if re.search(r"total|promedio|anual", y_raw + " " + q_raw, re.IGNORECASE):
            continue
        if y_raw:
            try:
                last_year = int(float(y_raw))
                if last_year < 1990 or last_year > 2100:
                    last_year = None
            except ValueError:
                pass
        if last_year is None:
            continue
        month = _parse_quarter_label(q_raw)
        if month is None:
            continue
        date = pd.Timestamp(year=last_year, month=month, day=1)
        for col, hdr in headers.items():
            v = cells.get((r, col), "").strip()
            if not v or v in ("...", "-", ".", "///"):
                continue
            try:
                val = float(v)
            except ValueError:
                continue
            rows.append(_build_canonical_row(
                source_dataset=source_dataset, sheet=sheet,
                series_id=f"{sheet}:{col}", name=hdr["name"], unit=hdr["unit"],
                freq="Q", geo_level=geo_level, date=date, value=val,
            ))
    return rows


def extract_14_7_01(z, ss, sheets) -> list[dict]:
    """Depósitos bancarios por trimestre (total en miles de pesos). 1992→."""
    rows = []
    for sname, target in sheets:
        if "trimestre" not in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "C": {"name": "depositos_total", "unit": "miles_pesos"},
            "D": {"name": "depositos_mn_total", "unit": "miles_pesos"},
            "E": {"name": "depositos_mn_sector_publico", "unit": "miles_pesos"},
            "F": {"name": "depositos_mn_sector_privado", "unit": "miles_pesos"},
        }
        rows.extend(_extract_quarter_table(
            cells, source_dataset="14_7_01", sheet="depositos_trim",
            geo_level="provincial", headers=headers,
            year_col="A", quarter_col="B", data_start_row=8,
        ))
        break
    return rows


def extract_14_7_02(z, ss, sheets) -> list[dict]:
    """Préstamos bancarios por trimestre (total en miles de pesos). 1992→."""
    rows = []
    for sname, target in sheets:
        if "trimestre" not in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "C": {"name": "prestamos_total", "unit": "miles_pesos"},
            "D": {"name": "prestamos_mn_total", "unit": "miles_pesos"},
            "E": {"name": "prestamos_mn_sector_publico", "unit": "miles_pesos"},
            "F": {"name": "prestamos_mn_sector_privado", "unit": "miles_pesos"},
        }
        rows.extend(_extract_quarter_table(
            cells, source_dataset="14_7_02", sheet="prestamos_trim",
            geo_level="provincial", headers=headers,
            year_col="A", quarter_col="B", data_start_row=7,
        ))
        break
    return rows


def extract_13_3_01(z, ss, sheets) -> list[dict]:
    """Exportaciones por grandes rubros (total provincial, mensual). 1988→."""
    rows = []
    for sname, target in sheets:
        if "por mes" not in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        headers = {
            "C": {"name": "exportaciones_total_provincial", "unit": "dolares"},
            "D": {"name": "exportaciones_primarios", "unit": "dolares"},
            "E": {"name": "exportaciones_moa", "unit": "dolares"},
            "F": {"name": "exportaciones_moi", "unit": "dolares"},
            "G": {"name": "exportaciones_combustibles", "unit": "dolares"},
        }
        rows.extend(_extract_year_month_table(
            cells, source_dataset="13_3_01", sheet="exportaciones_mensual",
            geo_level="provincial", headers=headers,
            year_col="A", month_col="B", data_start_row=7,
        ))
        break
    return rows


def extract_13_3_05(z, ss, sheets) -> list[dict]:
    """Importaciones totales provinciales (mensual, wide format). 1999→.

    Layout: products in rows, months in columns (Excel serial dates in row 3).
    Row 5 = TOTAL en dolares.
    """
    rows = []
    for sname, target in sheets:
        if "provincial mensual" not in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Row 3 has Excel serial dates as column headers
        epoch = pd.Timestamp("1899-12-30")
        month_cols: list[tuple[str, pd.Timestamp]] = []
        for col in _col_letter_range("B", "ZZ"):
            v = cells.get((3, col), "").strip()
            if not v:
                break
            try:
                serial = float(v)
                if serial < 30000 or serial > 80000:
                    continue
                date = (epoch + pd.Timedelta(days=int(serial))).replace(day=1)
                month_cols.append((col, date))
            except ValueError:
                break
        # Row 5: TOTAL en dolares
        for col, date in month_cols:
            v = cells.get((5, col), "").strip()
            if not v or v in (".", "-", "..."):
                continue
            try:
                val = float(v)
                if val <= 0:
                    continue
            except ValueError:
                continue
            rows.append(_build_canonical_row(
                source_dataset="13_3_05", sheet="importaciones_mensual",
                series_id="importaciones_total", name="importaciones_total",
                unit="dolares", freq="M", geo_level="provincial",
                date=date, value=val,
            ))
        break
    return rows


def extract_14_1_05(z, ss, sheets) -> list[dict]:
    """Ganado sacrificado por especie (mensual). 1980→."""
    rows = []
    species_map = {
        "bovinos": "bovinos_total_provincial",
        "ovinos": "ovinos_total_provincial",
        "porcinos": "porcinos_total_provincial",
    }
    for sname, target in sheets:
        key = sname.lower().rstrip()
        if key not in species_map:
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        series_name = species_map[key]
        headers = {"C": {"name": series_name, "unit": "cabezas"}}
        rows.extend(_extract_year_month_table(
            cells, source_dataset="14_1_05", sheet=key,
            geo_level="provincial", headers=headers,
            year_col="A", month_col="B", data_start_row=5,
        ))
    return rows


def _parse_trimester_label(label: str) -> pd.Timestamp | None:
    """Parse '3º Trimestre 2006' or '1º Trim 1996' → Q3 2006 end date.

    Handles both degree sign (°, U+00B0) and masculine ordinal (º, U+00BA).
    """
    m = re.search(r"(\d+)\s*[º°]?\s*[Tt]rim(?:estre)?\s+(\d{4})", label)
    if not m:
        return None
    q = int(m.group(1))
    year = int(m.group(2))
    month = q * 3
    return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.QuarterEnd(0)


def extract_03_1_14(z, ss, sheets) -> list[dict]:
    """Asalariados registrados del sector privado por rama (trimestral). 1996→.

    Layout: row 3 has quarter headers ('1° Trim 1996'), col A = sector code,
    col B = sector name, data starts row 5.
    Extracts total + key sectors mapped to IMAEF blocks.
    """
    rows = []
    sector_map = {
        "C": ("empleo_minas_canteras", "industria_hidrocarburos"),
        "D": ("empleo_industria_manufacturera", "industria_hidrocarburos"),
        "E": ("empleo_electricidad_gas_agua", "industria_hidrocarburos"),
        "F": ("empleo_construccion", "demanda_interna"),
        "G": ("empleo_comercio", "demanda_interna"),
        "H": ("empleo_hoteles_restaurantes", "turismo"),
        "I": ("empleo_transporte_comunicaciones", "demanda_interna"),
        "J": ("empleo_intermediacion_financiera", "demanda_interna"),
        "K": ("empleo_servicios_empresariales", "demanda_interna"),
        "M": ("empleo_ensenanza", "demanda_interna"),
        "N": ("empleo_salud", "demanda_interna"),
        "O": ("empleo_servicios_comunitarios", "demanda_interna"),
        "\xa0": ("empleo_privado_total", "demanda_interna"),
        "TOTAL": ("empleo_privado_total", "demanda_interna"),
    }
    for sname, target in sheets:
        if "03_1_14" not in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Row 3 has quarter headers
        quarter_cols: list[tuple[str, pd.Timestamp]] = []
        for col in _col_letter_range("C", "ZZ"):
            v = str(cells.get((3, col), "")).strip()
            if not v:
                break
            ts = _parse_trimester_label(v)
            if ts:
                quarter_cols.append((col, ts))
        # Scan rows for sector codes (start at row 5)
        for row_idx in range(5, 120):
            a_val = str(cells.get((row_idx, "A"), ""))
            # Don't strip - '\xa0' (nbsp) is the TOTAL row code and strip() removes it
            if a_val in sector_map:
                series_name, block = sector_map[a_val]
                for col, ts in quarter_cols:
                    v = str(cells.get((row_idx, col), "")).strip()
                    if not v or v in (".", "-", "...", "s", "S"):
                        continue
                    try:
                        val = float(v)
                    except ValueError:
                        continue
                    if val <= 0:
                        continue
                    rows.append(_build_canonical_row(
                        source_dataset="03_1_14", sheet="empleo_rama",
                        series_id=series_name, name=series_name,
                        unit="puestos", freq="Q", geo_level="provincial",
                        date=ts, value=val,
                    ))
        break
    return rows


def extract_03_2_06(z, ss, sheets) -> list[dict]:
    """Tasas de actividad, empleo, desocupación, subocupación (trimestral).

    Aglomerado Ushuaia-Río Grande. EPH continua trimestres.
    Row 5: headers (Actividad, Empleo, Desocupación, Subocupación, ...)
    Row 6: '%'
    Row 8+: data with period labels like '3° Trimestre 2006'.
    """
    rows = []
    rate_map = {
        "Actividad": "tasa_actividad",
        "Empleo": "tasa_empleo",
        "Desocupación": "tasa_desocupacion",
        "Desocupacion": "tasa_desocupacion",
        "Subocupación": "tasa_subocupacion",
        "Subocupacion": "tasa_subocupacion",
    }
    for sname, target in sheets:
        if "03_02_06" not in sname.lower() and "03_2_06" not in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Row 5 has headers
        col_rates: list[tuple[str, str]] = []
        for col in _col_letter_range("B", "Z"):
            v = str(cells.get((5, col), "")).strip()
            if v in rate_map:
                col_rates.append((col, rate_map[v]))
        # Data rows start at row 8
        for row_idx in range(8, 200):
            period_label = str(cells.get((row_idx, "A"), "")).strip()
            ts = _parse_trimester_label(period_label)
            if ts is None:
                continue
            for col, rate_name in col_rates:
                v = str(cells.get((row_idx, col), "")).strip()
                if not v or v in (".", "-", "..."):
                    continue
                try:
                    val = float(v)
                except ValueError:
                    continue
                val = val / 100.0
                rows.append(_build_canonical_row(
                    source_dataset="03_2_06", sheet="tasas_laborales",
                    series_id=rate_name, name=rate_name,
                    unit="tasa", freq="Q", geo_level="aglomerado",
                    date=ts, value=val,
                ))
        break
    return rows


def extract_13_2_09(z, ss, sheets) -> list[dict]:
    """Gastos por clasificación económica. Annual, 2018→.

    Wide layout: years in row 3 (cols B-H), categories in col A.
    Row 5: Gastos Corrientes
    Row 18: Gastos de Capital
    Values in millones de pesos.
    """
    rows = []
    for sname, target in sheets:
        if "ficha" in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)
        # Year headers in row 3
        year_map = {}
        for col in _col_letter_range("B", "H"):
            v = cells.get((3, col), "").strip().rstrip("*").strip()
            try:
                y = int(float(v))
                if 2015 <= y <= 2030:
                    year_map[col] = y
            except (ValueError, TypeError):
                continue
        # Extract Gastos Corrientes (row 5) and Gastos de Capital (row 18)
        for row_num, name in [(5, "gasto_corriente"), (18, "gasto_capital")]:
            for col, year in year_map.items():
                v = cells.get((row_num, col), "").strip()
                if not v or v in ("...", "-", ".", "///"):
                    continue
                try:
                    val = float(v)
                except ValueError:
                    continue
                rows.append(_build_canonical_row(
                    source_dataset="13_2_09", sheet="gasto_clasif_economica",
                    series_id=name, name=name, unit="millones_pesos",
                    freq="A", geo_level="provincial",
                    date=pd.Timestamp(year=year, month=12, day=1), value=val,
                ))
        break
    return rows


def extract_13_1_15(z, ss, sheets) -> list[dict]:
    """Deflactor implícito del PGB. Annual, 2004-2024, base 2004=100.

    Wide layout: years in row 3 (cols C-W), deflactor total row 4,
    sectoral deflactors rows 9-24 (sectores A-P).
    Sector F (Construcción) se usa como proxy de precios de compras gubernamentales.
    """
    rows = []
    for sname, target in sheets:
        if "ficha" in sname.lower():
            continue
        cells = _read_sheet_cells(z, "xl/" + target, ss)

        year_map = {}
        for col in _col_letter_range("C", "W"):
            v = cells.get((3, col), "").strip().rstrip("*").strip()
            try:
                y = int(float(v))
                if 2004 <= y <= 2030:
                    year_map[col] = y
            except (ValueError, TypeError):
                continue

        row_specs = [
            {"row": 4, "name": "deflactor_pgb_total", "unit": "indice_base_2004_100"},
            {"row": 9, "name": "deflactor_pgb_sector_A", "unit": "indice_base_2004_100"},
            {"row": 10, "name": "deflactor_pgb_sector_B", "unit": "indice_base_2004_100"},
            {"row": 11, "name": "deflactor_pgb_sector_C", "unit": "indice_base_2004_100"},
            {"row": 12, "name": "deflactor_pgb_sector_D", "unit": "indice_base_2004_100"},
            {"row": 13, "name": "deflactor_pgb_sector_E", "unit": "indice_base_2004_100"},
            {"row": 14, "name": "deflactor_pgb_sector_F_construccion", "unit": "indice_base_2004_100"},
            {"row": 15, "name": "deflactor_pgb_sector_G", "unit": "indice_base_2004_100"},
            {"row": 16, "name": "deflactor_pgb_sector_H", "unit": "indice_base_2004_100"},
            {"row": 17, "name": "deflactor_pgb_sector_I", "unit": "indice_base_2004_100"},
            {"row": 18, "name": "deflactor_pgb_sector_J", "unit": "indice_base_2004_100"},
            {"row": 19, "name": "deflactor_pgb_sector_K", "unit": "indice_base_2004_100"},
            {"row": 20, "name": "deflactor_pgb_sector_L", "unit": "indice_base_2004_100"},
            {"row": 21, "name": "deflactor_pgb_sector_M", "unit": "indice_base_2004_100"},
            {"row": 22, "name": "deflactor_pgb_sector_N", "unit": "indice_base_2004_100"},
            {"row": 23, "name": "deflactor_pgb_sector_O", "unit": "indice_base_2004_100"},
            {"row": 24, "name": "deflactor_pgb_sector_P", "unit": "indice_base_2004_100"},
        ]

        for spec in row_specs:
            r = spec["row"]
            for col, year in year_map.items():
                v = cells.get((r, col), "").strip()
                if not v or v in ("...", "-", ".", "///"):
                    continue
                try:
                    val = float(v)
                except ValueError:
                    continue
                rows.append(_build_canonical_row(
                    source_dataset="13_1_15", sheet="deflactores_pgb",
                    series_id=spec["name"], name=spec["name"], unit=spec["unit"],
                    freq="A", geo_level="provincial",
                    date=pd.Timestamp(year=year, month=12, day=1), value=val,
                ))
        break
    return rows


EXTRACTORS = {
    "13_2_01": extract_13_2_01,
    "14_5_03": extract_14_5_03,
    "15_3_01": extract_15_3_01,
    "14_3_03": extract_14_3_03,
    "14_2_01": extract_14_2_01,
    "16_1_01": extract_16_1_01,
    "16_1_03": extract_16_1_03,
    "14_4_01": extract_14_4_01,
    "14_5_02": extract_14_5_02,
    "14_1_12": extract_14_1_12,
    "15_3_02": extract_15_3_02,
    "13_2_04": extract_13_2_04,
    "16_4_01": extract_16_4_01,
    "21_1_01": extract_21_1_01,
    "14_3_01": extract_14_3_01,
    "14_3_02": extract_14_3_02,
    "16_3_01": extract_16_3_01,
    "16_1_04": extract_16_1_04,
    "14_7_01": extract_14_7_01,
    "14_7_02": extract_14_7_02,
    "13_3_01": extract_13_3_01,
    "13_3_05": extract_13_3_05,
    "14_1_05": extract_14_1_05,
    "03_1_14": extract_03_1_14,
    "03_2_06": extract_03_2_06,
    "13_2_09": extract_13_2_09,
    "13_1_15": extract_13_1_15,
}


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    STAGED.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for folder, fn in EXTRACTORS.items():
        try:
            z, ss, sheets = _open_dataset(folder)
            rows = fn(z, ss, sheets)
            z.close()
            n_series = len({(r["sheet"], r["series_id"]) for r in rows})
            logger.info(f"  {folder:<10s} {len(rows):>6d} rows, {n_series:>3d} series")
            all_rows.extend(rows)
        except FileNotFoundError as e:
            logger.warning(f"  {folder}: {e}")
        except Exception as e:
            logger.error(f"  {folder}: {type(e).__name__}: {e}")

    df = pd.DataFrame(all_rows)
    if df.empty:
        logger.warning("No rows extracted")
        return
    df.to_parquet(STAGED / "ipiec_targeted_series.parquet")
    df.to_csv(STAGED / "ipiec_targeted_series.csv", index=False)
    logger.info(f"Saved ipiec_targeted_series: {df.shape}")
    logger.info(f"  unique series: {df['series_uid'].nunique()}")
    logger.info(f"  by freq: {df.groupby('freq').size().to_dict()}")
    logger.info(f"  date range: {df['date'].min()} → {df['date'].max()}")


if __name__ == "__main__":
    run()
