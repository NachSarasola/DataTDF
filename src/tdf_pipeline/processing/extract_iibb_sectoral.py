"""Extract sectoral IIBB facturación from local CSV.

Reads "IIBB Facturación xSec 03-23 20dic24(serie local y CM).csv" with its
multi-header layout (año × régimen) and pivots to long format:
    code_clanae, descripcion, anio, regimen (local/CM), value

Maps single-letter sector codes (A-Q) to canonical VAB blocks. Used for:
    1. Caracterización económica (chapter 2 of thesis).
    2. Weights for IMAEF aggregate factor combination.

Output: data/staged/iibb_sectoral_annual.parquet
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
STAGED   = ROOT_DIR / "data" / "staged"
CSV_FILE = ROOT_DIR / "IIBB Facturación xSec 03-23 20dic24(serie local y CM).csv"

# Letter codes are the top level sectors (ClaNAE 2004 sections).
# Numeric codes are subdivisions.
SECTOR_LETTERS = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q"}

# Mapping to economic blocks used in DFM
SECTOR_TO_BLOCK = {
    "A": "primario",                # Agricultura, ganadería
    "B": "primario",                # Pesca
    "C": "industria_hidrocarburos", # Minas y canteras (incluye petróleo+gas)
    "D": "industria_hidrocarburos", # Manufactura (electrónica 19.640)
    "E": "industria_hidrocarburos", # Electricidad, gas y agua
    "F": "construccion",            # Construcción
    "G": "demanda_interna",         # Comercio
    "H": "turismo",                 # Hoteles y restaurantes
    "I": "demanda_interna",         # Transporte + comunicaciones (mezcla con turismo, simplificamos)
    "J": "demanda_interna",         # Intermediación financiera
    "K": "demanda_interna",         # Inmobiliarias y empresariales
    "L": "sector_publico",          # Administración pública
    "M": "sector_publico",          # Enseñanza
    "N": "sector_publico",          # Salud
    "O": "demanda_interna",         # Otros servicios
    "P": "demanda_interna",         # Hogares como empleadores
    "Q": "otros",                   # Extraterritoriales
}


def _is_top_level(code: str) -> bool:
    """A code is top-level if it is a single uppercase letter."""
    return isinstance(code, str) and code in SECTOR_LETTERS


def extract_iibb_sectoral() -> pd.DataFrame:
    """Read and pivot the IIBB sectoral CSV into long format."""
    if not CSV_FILE.exists():
        raise FileNotFoundError(f"IIBB CSV not found: {CSV_FILE}")

    df = pd.read_csv(CSV_FILE, header=[0, 1], encoding="latin1", thousands=",")

    # First two columns are code + description
    code_col = df.columns[0]
    desc_col = df.columns[1]
    code = df[code_col].astype(str).str.strip()
    desc = df[desc_col].astype(str).str.strip()

    rows = []
    # Year columns come in pairs (local, Multilateral)
    for col in df.columns[2:]:
        year_lvl, regimen_lvl = col
        year_str = year_lvl
        if year_str.startswith("Unnamed"):
            continue
        try:
            year = int(year_str)
        except (ValueError, TypeError):
            continue

        regimen = regimen_lvl.strip().lower()
        if regimen not in ("local", "multilateral"):
            continue

        # For each row, capture value
        # The "Multilateral" value lives in the column right after the year
        if regimen == "local":
            local_val = df[col]
            # Find the corresponding Multilateral column (next col)
            idx_in_df = list(df.columns).index(col)
            if idx_in_df + 1 < len(df.columns):
                ml_col = df.columns[idx_in_df + 1]
                ml_val = df[ml_col]
            else:
                ml_val = pd.Series([None] * len(df))

            for i in range(len(df)):
                c = code.iloc[i]
                d = desc.iloc[i]
                if c in ("nan", "TOTAL", ""):
                    continue
                rows.append({
                    "code_clanae": c,
                    "descripcion": d,
                    "anio": year,
                    "regimen": "local",
                    "value": local_val.iloc[i],
                })
                rows.append({
                    "code_clanae": c,
                    "descripcion": d,
                    "anio": year,
                    "regimen": "multilateral",
                    "value": ml_val.iloc[i],
                })

    long_df = pd.DataFrame(rows)

    # Filter to numeric (drop NaN, dashes, etc.)
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    long_df = long_df.dropna(subset=["value"])

    # Mark top-level sector rows
    long_df["is_top_level"] = long_df["code_clanae"].apply(_is_top_level)

    # Assign block to top-level rows
    long_df["block"] = long_df["code_clanae"].map(
        lambda c: SECTOR_TO_BLOCK.get(c, "subsector") if _is_top_level(c) else "subsector"
    )

    long_df["unit"] = "miles de pesos corrientes"
    long_df["source_family"] = "iibb_local"
    long_df["source_priority"] = 250

    return long_df


def compute_sector_weights(iibb_long: pd.DataFrame, base_years: tuple[int, int] = (2020, 2024)) -> pd.DataFrame:
    """Compute sector weights for IMAEF aggregation from IIBB facturación."""
    top = iibb_long[iibb_long["is_top_level"]]
    base = top[(top["anio"] >= base_years[0]) & (top["anio"] <= base_years[1])]
    # Sum local + multilateral; average across base years
    by_sector = base.groupby(["code_clanae", "block"])["value"].sum().reset_index()
    by_sector["weight"] = by_sector["value"] / by_sector["value"].sum()
    # Aggregate weights by block
    block_weights = by_sector.groupby("block")["weight"].sum().reset_index()
    block_weights.columns = ["block", "weight_share"]
    return block_weights.sort_values("weight_share", ascending=False)


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    STAGED.mkdir(parents=True, exist_ok=True)

    df = extract_iibb_sectoral()
    df.to_parquet(STAGED / "iibb_sectoral_annual.parquet")
    df.to_csv(STAGED / "iibb_sectoral_annual.csv", index=False)
    logger.info(f"Saved iibb_sectoral_annual: {df.shape}, years={sorted(df['anio'].unique())}")

    weights = compute_sector_weights(df)
    weights.to_csv(STAGED / "iibb_sector_weights.csv", index=False)
    logger.info(f"Block weights from IIBB (2020-2024 avg):")
    for _, row in weights.iterrows():
        logger.info(f"  {row['block']:<28s} {row['weight_share']*100:6.2f}%")


if __name__ == "__main__":
    run()
