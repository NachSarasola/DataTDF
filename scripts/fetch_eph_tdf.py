"""Fetch EPH (Encuesta Permanente de Hogares) data for TDF aglomerados.

INDEC publishes quarterly labor market microdata for:
  - Gran Ushuaia (aglomerado 94)
  - Río Grande (aglomerado 93)

This script downloads the individual-level EPH microdata, filters for TDF
aglomerados, and computes quarterly aggregates:
  - empleo_publico_asalariado: % of wage-earners in public sector (cat_ocup=3, caes_*)
  - tasa_empleo_publico: public employees / active population
  - salario_mediano_publico: median real wage, public sector

Output: data/manual/eph_tdf_empleo.csv
  date (quarter-start) | empleo_publico_asalariado | tasa_empleo_publico | salario_mediano_publico | aglomerado

Usage:
  python scripts/fetch_eph_tdf.py
  python scripts/fetch_eph_tdf.py --from-year 2016 --to-year 2024

Note:
  EPH microdata files are ~5-15 MB each (one per quarter). They are downloaded
  to data/manual/eph_raw/ and NOT committed to git (add to .gitignore).
  Re-running skips already-downloaded quarters.

INDEC EPH download page:
  https://www.indec.gob.ar/indec/web/Institucional-Indec-BasesDeDatos-1
"""
from __future__ import annotations

import argparse
import logging
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

ROOT_DIR   = Path(__file__).resolve().parents[1]
MANUAL_DIR = ROOT_DIR / "data" / "manual"
RAW_DIR    = MANUAL_DIR / "eph_raw"

# INDEC EPH individual-level microdata base URL pattern (varies by year/quarter)
# Format changed in 2016Q1: new microdata format.
EPH_BASE_URL = "https://www.indec.gob.ar/ftp/cuadros/menusuperior/eph"

# TDF aglomerado codes in EPH
TDF_AGLOMERADOS = {93: "Rio Grande", 94: "Ushuaia"}

# EPH variable codes for public sector identification
# CAT_OCUP == 3: asalariados; PP04D_COD or CODIGO_ACTIVIDAD starts with 84 (admin pública)
EPH_SECTOR_PUBLICO_CAES = "84"  # Administración pública y defensa


def _quarter_filename(year: int, quarter: int) -> str:
    """INDEC EPH filename convention (post-2016 format)."""
    return f"usu_individual_T{quarter}{str(year)[2:]}.txt"


def _zip_url(year: int, quarter: int) -> str:
    """Construct download URL for a given year/quarter."""
    fn = f"EPH_usu_individual_T{quarter}_{year}_txt.zip"
    return f"{EPH_BASE_URL}/{fn}"


def _download_quarter(year: int, quarter: int, raw_dir: Path) -> Path | None:
    """Download and extract EPH individual file for one quarter. Returns .txt path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    txt_name = _quarter_filename(year, quarter)
    out_path = raw_dir / txt_name

    if out_path.exists():
        logger.debug("Already downloaded: %s", txt_name)
        return out_path

    url = _zip_url(year, quarter)
    logger.info("Downloading %s...", url)
    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Download failed (%dQ%d): %s", year, quarter, exc)
        return None

    try:
        with zipfile.ZipFile(BytesIO(resp.content)) as zf:
            for member in zf.namelist():
                if member.lower().endswith(".txt"):
                    zf.extract(member, raw_dir)
                    extracted = raw_dir / member
                    if extracted != out_path:
                        extracted.rename(out_path)
                    break
    except zipfile.BadZipFile as exc:
        logger.warning("Bad zip (%dQ%d): %s", year, quarter, exc)
        return None

    return out_path if out_path.exists() else None


def _process_quarter(txt_path: Path, year: int, quarter: int) -> pd.DataFrame | None:
    """Read EPH individual file and compute TDF public-sector aggregates."""
    try:
        df = pd.read_csv(txt_path, sep=";", encoding="latin-1", low_memory=False)
    except Exception as exc:
        logger.warning("Could not read %s: %s", txt_path, exc)
        return None

    # Standardize column names (EPH changed names over time)
    df.columns = df.columns.str.upper()

    # Filter TDF
    if "AGLOMERADO" not in df.columns:
        logger.warning("AGLOMERADO column missing in %s", txt_path.name)
        return None
    df_tdf = df[df["AGLOMERADO"].isin(TDF_AGLOMERADOS.keys())].copy()
    if df_tdf.empty:
        logger.warning("No TDF rows in %s", txt_path.name)
        return None

    # Identify economically active population and wage-earners
    # ESTADO: 1=ocupado, 2=desocupado, 3=inactivo
    # CAT_OCUP: 1=patron, 2=cuenta_propia, 3=asalariado, 4=trabajador_familiar
    occupied = df_tdf[df_tdf.get("ESTADO", pd.Series(dtype=int)) == 1] if "ESTADO" in df_tdf.columns else df_tdf
    wage_earners = occupied[occupied.get("CAT_OCUP", pd.Series(dtype=int)) == 3] if "CAT_OCUP" in occupied.columns else occupied

    # Public sector: PP04D_COD or CODIGO_ACTIVIDAD starts with "84"
    caes_col = next((c for c in ["PP04D_COD", "CODIGO_ACTIVIDAD", "CAES_CLANAE"] if c in wage_earners.columns), None)
    if caes_col:
        public = wage_earners[wage_earners[caes_col].astype(str).str.startswith(EPH_SECTOR_PUBLICO_CAES)]
    else:
        logger.warning("No activity code column found in %s — using CAT_OCUP proxy.", txt_path.name)
        # Fallback: public sector often coded in SECTOR_PRIVADO_PUBLICO
        sp_col = next((c for c in ["SECTOR_PRIVADO_PUBLICO", "PP04A"] if c in wage_earners.columns), None)
        if sp_col:
            public = wage_earners[wage_earners[sp_col].astype(str) == "2"]
        else:
            return None

    # Weighted aggregates using PONDERA (expansion weights)
    pondera_col = "PONDERA" if "PONDERA" in df_tdf.columns else None
    w_total   = df_tdf[pondera_col].sum() if pondera_col else len(df_tdf)
    w_public  = public[pondera_col].sum() if pondera_col and not public.empty else len(public)
    w_wearner = wage_earners[pondera_col].sum() if pondera_col else len(wage_earners)

    tasa_empleo_publico = w_public / w_total * 100 if w_total > 0 else float("nan")
    pct_asalariados_pub = w_public / w_wearner * 100 if w_wearner > 0 else float("nan")

    # Median real wage (P21 = ingreso laboral principal)
    salario_mediano = float("nan")
    if "P21" in public.columns and not public.empty:
        salario_mediano = float(public["P21"].replace(0, float("nan")).dropna().median())

    date = pd.Timestamp(year=year, month=(quarter - 1) * 3 + 1, day=1)
    return pd.DataFrame([{
        "date":                       date,
        "quarter":                    quarter,
        "year":                       year,
        "empleo_publico_asalariado":  round(pct_asalariados_pub, 2),
        "tasa_empleo_publico":        round(tasa_empleo_publico, 2),
        "salario_mediano_publico":    round(salario_mediano, 0) if not pd.isna(salario_mediano) else float("nan"),
        "n_obs":                      len(df_tdf),
    }])


def build_eph_tdf(from_year: int = 2004, to_year: int | None = None) -> pd.DataFrame:
    """Download and process all EPH quarters for TDF. Returns combined DataFrame."""
    if to_year is None:
        to_year = pd.Timestamp.today().year

    all_quarters: list[pd.DataFrame] = []
    for year in range(from_year, to_year + 1):
        for q in range(1, 5):
            # Skip future quarters
            ref_date = pd.Timestamp(year=year, month=(q - 1) * 3 + 1, day=1)
            if ref_date > pd.Timestamp.today():
                continue
            txt_path = _download_quarter(year, q, RAW_DIR)
            if txt_path is None:
                continue
            processed = _process_quarter(txt_path, year, q)
            if processed is not None:
                all_quarters.append(processed)

    if not all_quarters:
        logger.error("No EPH quarters processed.")
        return pd.DataFrame()

    combined = pd.concat(all_quarters, ignore_index=True).set_index("date").sort_index()
    return combined


def run(from_year: int = 2016, to_year: int | None = None) -> None:
    """Download EPH TDF data and save to data/manual/eph_tdf_empleo.csv."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    MANUAL_DIR.mkdir(parents=True, exist_ok=True)

    df = build_eph_tdf(from_year=from_year, to_year=to_year)
    if df.empty:
        logger.error("eph_tdf_empleo.csv not saved.")
        return

    out_path = MANUAL_DIR / "eph_tdf_empleo.csv"
    df.to_csv(out_path)
    logger.info(
        "eph_tdf_empleo.csv saved: %d quarters (%s → %s)",
        len(df),
        df.index.min().strftime("%Y-Q%q") if hasattr(df.index.min(), "quarter") else str(df.index.min())[:7],
        df.index.max().strftime("%Y") if hasattr(df.index.max(), "year") else str(df.index.max())[:7],
    )
    logger.info("\n%s", df.tail(8).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch EPH TDF public sector employment data")
    parser.add_argument("--from-year", type=int, default=2016, help="First year to download (default: 2016)")
    parser.add_argument("--to-year",   type=int, default=None,  help="Last year to download (default: current)")
    args = parser.parse_args()
    run(from_year=args.from_year, to_year=args.to_year)
