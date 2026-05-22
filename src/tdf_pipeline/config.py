from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT_DIR
    raw_local: Path = ROOT_DIR / "data" / "raw" / "local"
    raw_ipiec: Path = ROOT_DIR / "data" / "raw" / "ipiec"
    registry: Path = ROOT_DIR / "data" / "registry"
    staged: Path = ROOT_DIR / "data" / "staged"
    curated: Path = ROOT_DIR / "data" / "curated"
    quality: Path = ROOT_DIR / "data" / "quality"
    analytics: Path = ROOT_DIR / "data" / "analytics"
    notebooks: Path = ROOT_DIR / "data" / "notebooks"
    logs: Path = ROOT_DIR / "logs"

    local_bem_pep_ce: Path = ROOT_DIR / "datos_informes_R.xlsx"
    local_pgb_closure: Path = ROOT_DIR / "Modelo cierre 18abr25.xlsx"


IPIEC_PORTAL_URL = "https://ipiec.tierradelfuego.gob.ar/estadisticas-economicas-2/"
IPIEC_CATALOG_PDF_URL = (
    "https://ipiec.tierradelfuego.gob.ar/wp-content/uploads/2026/03/"
    "Contenido-del-Banco-de-Datos-IPIEC-4.pdf"
)
IPIEC_PGB_METHOD_URL = (
    "https://ipiec.tierradelfuego.gob.ar/wp-content/uploads/2025/04/"
    "Manual-Metodologico-PGB-F2025.pdf"
)
IPIEC_CST_METHOD_URL = (
    "https://ipiec.tierradelfuego.gob.ar/wp-content/uploads/2025/07/"
    "Metodologia-CST-TDF-2027-2023_vf25.pdf"
)

SPECIAL_TOKENS_TO_NA = {
    "…",
    "...",
    "///",
    ".",
    "0 0",
    ",,,",
    "-",
    "",
}

ERROR_TOKENS = {"#REF!", "#DIV/0!", "#VALUE!", "#N/A", "#NUM!", "#NAME?"}

PGB_BASELINE_START = date(2004, 1, 1)
PGB_BASELINE_END = date(2024, 12, 31)
PGB_EXCLUDED_YEAR = 2025

# Higher value = preferred source when overlaps are detected.
SOURCE_PRIORITY = {
    "ipiec_portal": 300,
    "modelo_cierre_local": 200,
    "datos_informes_local": 100,
}

CANONICAL_SERIES_COLUMNS = [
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

