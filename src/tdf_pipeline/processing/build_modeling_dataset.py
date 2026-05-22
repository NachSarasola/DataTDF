"""Build clean modeling dataset for DFM-based IMAEF and annual PGB nowcasting.

v7: STL seasonal adjustment added (log-level, before log-diff, tcode=2 monthly only).
Quarterly series (banking, employment) kept sparse in monthly grid — no forward-fill;
Kalman filter interpolates naturally. KNOWN_BREAKS cleared (plan B2-B4).

v6: Annual PGB target (13_1_09, 21 obs); DFM is monthly-only; block weights
from PGB sectorial (13_1_11). Panel extended with hydrocarbons, trade, banking,
livestock, and Parque Nacional from IPIEC sources.

Nominal series deflated by spliced IPC (IPC-GBA 2004-2016 + IPC Patagonia 2017-2026).

Outputs:
    data/analytics/target_pgb_annual.parquet  — annual PGB (21 obs, from extract_pgb_sectoral)
    data/analytics/target_vabk_q.parquet      — quarterly VABk reference (unchanged)
    data/analytics/indicators_m.parquet       — monthly wide panel
    data/analytics/modeling_transforms.csv    — indicator metadata
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

logger = logging.getLogger(__name__)

# Seasonal adjustment flag — set False to skip STL (e.g. for speed in tests)
APPLY_SEASONAL_ADJUSTMENT: bool = True
# Minimum non-NaN observations required for reliable STL (3 full seasonal cycles)
_MIN_SA_OBS: int = 36

ROOT_DIR  = Path(__file__).resolve().parents[3]
CURATED   = ROOT_DIR / "data" / "curated"
STAGED    = ROOT_DIR / "data" / "staged"
ANALYTICS = ROOT_DIR / "data" / "analytics"

DATE_MIN = "2004-01-01"
DATE_MAX = "2026-12-31"

TARGET_UID = "VABk::VABk::VABk:R8"

# ---------- INDICATOR CATALOG ----------
# Each entry: (source, lookup_key, label, block, transform_code, deflate)
# transform_code: 2=log_diff, 4=diff, 5=level
# deflate=True: divide by IPC before applying transform (for nominal series)
INDICATOR_CATALOG = [
    # ===== F1: DEMANDA INTERNA =====
    # Consumo: supermercados — deflated by IPC
    ("panel_curated", "14_6_01::14_6_01::14_6_01:B", "supermerc_ventas_total",     "demanda_interna", 2, True),
    ("panel_curated", "14_6_01::14_6_01::14_6_01:D", "supermerc_almacen",          "demanda_interna", 2, True),
    ("panel_curated", "14_6_01::14_6_01::14_6_01:G", "supermerc_carnes",           "demanda_interna", 2, True),
    ("panel_curated", "14_6_01::14_6_01::14_6_01:J", "supermerc_limpieza_perfum",  "demanda_interna", 2, True),
    ("panel_curated", "14_6_01::14_6_01::14_6_01:L", "supermerc_electronicos",     "demanda_interna", 2, True),
    # Recaudación / IIBB — deflated by IPC
    ("ipiec_targeted", "recaudacion_total",           "recaudacion_total",          "demanda_interna", 2, True),
    ("ipiec_targeted", "convenio_multilateral",       "iibb_convenio_multilateral", "demanda_interna", 2, True),
    # Salarios sectoriales — deflated by IPC
    ("ipiec_targeted", "salario_sector_g",            "salario_sector_comercio",    "demanda_interna", 2, True),
    ("ipiec_targeted", "salario_sector_d",            "salario_sector_manufactura", "demanda_interna", 2, True),
    ("ipiec_targeted", "salario_sector_h",            "salario_sector_hoteles_rest","demanda_interna", 2, True),
    ("ipiec_targeted", "salario_sector_c",            "salario_sector_minas",       "demanda_interna", 2, True),
    ("ipiec_targeted", "salario_sector_b",            "salario_sector_pesca",       "demanda_interna", 2, True),
    # Electricidad domiciliaria
    ("ipiec_targeted", "elec_tot_uso_general",        "elec_uso_general",           "demanda_interna", 2, True),
    # Construcción (14_4_01) — series completa desde 2000
    ("ipiec_targeted", "permisos_total",              "construccion_permisos",      "demanda_interna", 2, False),
    ("ipiec_targeted", "permisos_superficie_m2",      "construccion_superficie",    "demanda_interna", 2, False),
    # ZAL industry (demanda interna: retail re-export, not hydrocarbon-linked)
    ("ipiec_targeted", "ind_plastica_total_kg",       "ind_plastica_total_kg",      "demanda_interna", 2, False),
    ("ipiec_targeted", "ind_personal_confeccionista", "ind_personal_confeccionista","demanda_interna", 2, False),
    ("ipiec_targeted", "ind_personal_plastica",       "ind_personal_plastica",      "demanda_interna", 2, False),
    # Banca — quarterly stocks; non-quarter months are NaN (Kalman interpolates)
    ("ipiec_targeted", "depositos_total",             "depositos_bancarios",        "demanda_interna", 2, True),
    ("ipiec_targeted", "prestamos_total",             "prestamos_bancarios",        "demanda_interna", 2, True),
    # Importaciones totales (insumos industriales) — deflated by IPC
    ("ipiec_targeted", "importaciones_total",         "importaciones_total",        "demanda_interna", 2, True),
    # Empleo registrado privado (03_1_14, trimestral, 1996→, ffill a mensual)
    # Indicador real (no requiere deflación), captura actividad por rama
    ("ipiec_targeted", "empleo_privado_total",        "empleo_privado_total",       "demanda_interna", 2, False),
    ("ipiec_targeted", "empleo_comercio",             "empleo_comercio",            "demanda_interna", 2, False),
    ("ipiec_targeted", "empleo_construccion",         "empleo_construccion",        "demanda_interna", 2, False),
    ("ipiec_targeted", "empleo_transporte_comunicaciones", "empleo_transporte_comunicaciones", "demanda_interna", 2, False),
    ("ipiec_targeted", "empleo_industria_manufacturera", "empleo_industria_manufacturera", "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "empleo_minas_canteras",       "empleo_minas_canteras",      "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "empleo_hoteles_restaurantes", "empleo_hoteles_restaurantes","turismo", 2, False),
    # Tasa de desocupación (03_2_06, EPH, trimestral, ffill a mensual)
    # Leading indicator de recesión; se usa en nivel (no log_diff)
    ("ipiec_targeted", "tasa_desocupacion",           "tasa_desocupacion",          "demanda_interna", 4, False),

    # ===== F2: TURISMO =====
    ("ipiec_targeted", "aereo_ushuaia_desembarcados",    "aereo_ushuaia_desembarcados",    "turismo", 2, False),
    ("ipiec_targeted", "aereo_ushuaia_embarcados",       "aereo_ushuaia_embarcados",       "turismo", 2, False),
    ("ipiec_targeted", "aereo_riogrande_desembarcados",  "aereo_riogrande_desembarc",      "turismo", 2, False),
    ("ipiec_targeted", "pernoctaciones_total_ush",       "pernoctaciones_ushuaia",         "turismo", 2, False),
    ("ipiec_targeted", "pernoctaciones_no_residentes_ush","pernoctaciones_no_residentes",  "turismo", 2, False),
    ("ipiec_targeted", "viajeros_total_ush",             "viajeros_ushuaia",               "turismo", 2, False),
    ("panel_curated",  "14_5_04::por mes::por mes:B",    "frontera_total_movimientos",     "turismo", 2, False),
    ("panel_curated",  "14_5_04::por mes::por mes:C",    "frontera_entrada_personas",      "turismo", 2, False),
    ("ipiec_targeted", "toh_ushuaia",                    "toh_ushuaia",                    "turismo", 2, False),
    # Parque Nacional desde IPIEC 16_1_04 (2015→, reemplaza fuente bem_pep_ce)
    ("ipiec_targeted", "visitas_parque_total",           "visitas_parque_nacional",        "turismo", 2, False),

    # --- Phase 3: High-value additions ---
    # Capacidad y ocupacion hotelera (senal directa de actividad turistica)
    ("ipiec_targeted", "hab_disp_ush",                   "habitaciones_disponibles_ush",   "turismo", 2, False),
    ("ipiec_targeted", "hab_ocu_ush",                    "habitaciones_ocupadas_ush",      "turismo", 2, False),
    ("ipiec_targeted", "plazas_disp_ush",                "plazas_disponibles_ush",         "turismo", 2, False),
    ("ipiec_targeted", "plazas_ocu_ush",                 "plazas_ocupadas_ush",            "turismo", 2, False),
    ("ipiec_targeted", "top_ushuaia",                    "top_ushuaia",                    "turismo", 2, False),

    # ===== F3: INDUSTRIA + HIDROCARBUROS =====
    # Electrónica ZAL
    ("ipiec_targeted", "ind_electronica_total",          "ind_electronica_total",          "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "ind_electronica_celulares",      "ind_electronica_celulares",      "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "ind_electronica_televisores",    "ind_electronica_televisores",    "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "ind_electronica_acondaire",      "ind_electronica_acondaire",      "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "ind_textil_total",               "ind_textil_total",               "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "elec_tot_grandes_demandas",      "elec_grandes_demandas",          "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "elec_tot_medianas_demandas",     "elec_medianas_demandas",         "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "ind_personal_electronica",       "ind_personal_electronica",       "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "ind_estab_electronica",          "ind_estab_electronica",          "industria_hidrocarburos", 2, False),
    # Hidrocarburos (nuevo: 14_2_01, cobertura completa 2001→)
    ("ipiec_targeted", "petroleo_crudo",                 "petroleo_crudo",                 "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "gas_natural",                    "gas_natural",                    "industria_hidrocarburos", 2, False),
    # Exportaciones (indica actividad industrial/hidrocarburos)
    ("ipiec_targeted", "exportaciones_total_provincial", "exportaciones_total",            "industria_hidrocarburos", 2, True),
    # Ganadería (sector primario provincial)
    ("ipiec_targeted", "bovinos_total_provincial",       "ganaderia_bovinos",              "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "ovinos_total_provincial",        "ganaderia_ovinos",               "industria_hidrocarburos", 2, False),

    # ===== v8: datasets IPIEC sin usar (expansión de cobertura sectorial) =====
    # Pesca — producción física: desembarques (1990→) e industrialización (2013→)
    ("ipiec_targeted", "pesca_desembarques_total",       "pesca_desembarques",             "industria_hidrocarburos", 2, False),
    ("ipiec_targeted", "ind_pesca_total",                "pesca_industrial",               "industria_hidrocarburos", 2, False),
    # Hidrocarburos — regalías (fiscal; refleja producción y precio) — deflactado
    ("ipiec_targeted", "regalias",                       "regalias_hidrocarburos",         "industria_hidrocarburos", 2, True),
    # Combustibles — ventas al mercado; proxy de actividad de bajo rezago de publicación
    ("ipiec_targeted", "combustibles_total",             "combustibles_ventas",            "demanda_interna", 2, False),
    ("ipiec_targeted", "combustibles_gasoil",            "combustibles_gasoil",            "industria_hidrocarburos", 2, False),
    # Patentamientos de autos — consumo de bienes durables
    ("ipiec_targeted", "patentamiento_autos",            "patentamiento_autos",            "demanda_interna", 2, False),
    # Empleo en servicios (salud y enseñanza) — trimestral EPH
    ("ipiec_targeted", "empleo_salud",                   "empleo_salud",                   "demanda_interna", 2, False),
    ("ipiec_targeted", "empleo_ensenanza",               "empleo_ensenanza",               "demanda_interna", 2, False),
    # Tasa de empleo (EPH) — mercado laboral; nivel (diff), no log_diff
    ("ipiec_targeted", "tasa_empleo",                    "tasa_empleo",                    "demanda_interna", 4, False),
    # Sector público — proxies disponibles desde IPIEC sin EPH
    # depositos_mn_sector_publico: cuenta bancaria del gobierno provincial (14_7_01, trimestral)
    # Sube cuando llega coparticipación, baja cuando se pagan sueldos → proxy de flujo fiscal
    ("ipiec_targeted", "depositos_mn_sector_publico",   "depositos_publico",              "demanda_interna", 2, True),
    # salario_sector_m/n: remuneración promedio privada en enseñanza y salud (21_1_01, mensual)
    # En TDF la remuneración privada en estas ramas sigue de cerca las paritarias públicas
    ("ipiec_targeted", "salario_sector_m",               "salario_sector_ensenanza",       "demanda_interna", 2, True),
    ("ipiec_targeted", "salario_sector_n",               "salario_sector_salud",           "demanda_interna", 2, True),
    # Sector público — EPH directa (03_2_05): % de ocupados en admin pública, enseñanza, salud
    # Fuente: IPIEC / EPH INDEC, Ushuaia-Río Grande, 2011-2024. Trimestral.
    # tcode=4 (diff): mide cambio en share de empleo público → positivo = expansión del estado
    ("eph_manual", "empleo_admin_publica",               "empleo_admin_publica",           "demanda_interna", 4, False),
    ("eph_manual", "empleo_rama_ensenanza",              "empleo_rama_ensenanza",          "demanda_interna", 4, False),
    ("eph_manual", "empleo_rama_salud",                  "empleo_rama_salud",              "demanda_interna", 4, False),
    # ===== v8: indicadores nacionales (conditioning del ciclo) =====
    # Solo entran si data/manual/national_indicators.csv tiene datos; si no, MISSING.
    ("national_manual", "emae",                          "emae_nacional",                  "demanda_interna", 2, False),
]

# Indicators dropped due to near-zero DFM loadings (|loading| < 0.05).
# These dilute the signal without contributing to factor estimation.
# See dfm_loadings.csv for full loading table.
DROPPED_INDICATORS = {
    "supermerc_electronicos", "iibb_convenio_multilateral",
    "salario_sector_hoteles_rest", "salario_sector_minas", "salario_sector_pesca",
    "elec_uso_general", "construccion_superficie",
    "ind_plastica_total_kg", "ind_personal_confeccionista", "ind_personal_plastica",
    "importaciones_total", "empleo_hoteles_restaurantes",
    "ind_electronica_total", "ind_electronica_celulares",
    "ind_textil_total", "ind_estab_electronica",
    "gas_natural", "exportaciones_total",
    "ganaderia_bovinos", "ganaderia_ovinos",
    "pesca_desembarques", "pesca_industrial",
    "regalias_hidrocarburos", "patentamiento_autos",
    # C1: emae_nacional — correlación -0.084 con IMAEF (TDF desacoplada del ciclo nacional)
    "emae_nacional",
    # C3: turismo redundante — indicadores con alta colinealidad o cobertura limitada
    "aereo_riogrande_desembarc",    # río grande ≈ ushuaia pero más corto y ruidoso
    "pernoctaciones_no_residentes", # subconjunto de pernoctaciones_ushuaia
    "viajeros_ushuaia",             # correlación >0.95 con pernoctaciones_ushuaia
    "frontera_entrada_personas",    # solo hasta 2022, muy incompleto
    "visitas_parque_nacional",      # desde 2015, cobertura parcial
    "habitaciones_disponibles_ush", # oferta (supply-side), no demanda; ruido COVID
    "plazas_disponibles_ush",       # ídem habitaciones_disponibles_ush
    "plazas_ocupadas_ush",          # colineal con toh_ushuaia
}


def _load_ipc_deflator() -> pd.Series | None:
    """Load spliced deflator (preferred) or IPC deflator (fallback).

    The spliced deflator uses Construction (F) implicit PGB deflator for
    2004-2022 and IPC Patagonia for 2023-2026, avoiding the endogeneity
    of the total PGB deflator and the bias of IPC Patagonia for government
    purchases.

    Returns monthly series (annual values forward-filled within each year).
    """
    spliced_path = ANALYTICS / "deflator_spliced.parquet"
    if spliced_path.exists():
        df = pd.read_parquet(spliced_path)
        s = df.set_index("date")["deflator_spliced"]
        s.index = pd.to_datetime(s.index)
        s_monthly = s.resample("MS").ffill()
        logger.info("Using spliced deflator (Construction 2004-2022 + IPC 2023-2026)")
        return s_monthly

    ipc_path = ANALYTICS / "ipc_deflator.parquet"
    if not ipc_path.exists():
        logger.warning("No deflator found. Nominal series will NOT be deflated.")
        return None
    ipc = pd.read_parquet(ipc_path)
    ipc = ipc.drop_duplicates(subset=["date"], keep="last")
    s = ipc.set_index("date")["ipc_index"]
    s.index = pd.to_datetime(s.index)
    logger.info("Using IPC deflator (fallback)")
    return s.asfreq("MS")


def _load_national_indicators() -> pd.DataFrame | None:
    """Load national conditioning indicators (EMAE, TCR) from a manual CSV.

    File: data/manual/national_indicators.csv. Returns a DataFrame indexed by
    month-start Timestamps, or None if the file is absent or has no data rows.
    """
    path = ROOT_DIR / "data" / "manual" / "national_indicators.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, comment="#")
    if df.empty or "date" not in df.columns:
        return None
    df = df.dropna(how="all", subset=[c for c in df.columns if c != "date"])
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def _load_eph_ocupados() -> pd.DataFrame | None:
    """Load EPH occupied population by branch (03_2_05) from manual CSV.

    File: data/manual/eph_ocupados_rama.csv — wide format, one col per series,
    index = quarter-start dates. Quarterly frequency.
    Source: IPIEC / EPH INDEC, Ushuaia-Río Grande aglomerado.
    """
    path = ROOT_DIR / "data" / "manual" / "eph_ocupados_rama.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    df.columns.name = None
    return df.sort_index()


def _winsorize_series(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    lo, hi = s.quantile(lower), s.quantile(upper)
    return s.clip(lower=lo, upper=hi)


def _load_source_panels() -> dict[str, pd.DataFrame]:
    panels = {}
    pc_path = CURATED / "series_panel.parquet"
    if pc_path.exists():
        df = pd.read_parquet(pc_path)
        df = df[(df["date"] >= DATE_MIN) & (df["date"] <= DATE_MAX) & ~df["is_error_token"]]
        df = df[df["value"].notna()]
        panels["panel_curated"] = df

    for src, fname in [("ipiec_targeted", "ipiec_targeted_series.parquet"),
                       ("bem_pep_ce", "bem_pep_ce_series.parquet")]:
        path = STAGED / fname
        if path.exists():
            df = pd.read_parquet(path)
            df = df[(df["date"] >= DATE_MIN) & (df["date"] <= DATE_MAX)]
            df = df[df["value"].notna()]
            df = df[~df["is_error_token"]] if "is_error_token" in df.columns else df
            panels[src] = df
    return panels


def _extract_series(panels: dict, source: str, key: str) -> pd.Series | None:
    # National conditioning indicators come from a manual CSV, not the panels.
    if source == "national_manual":
        nat = _load_national_indicators()
        if nat is None or key not in nat.columns:
            return None
        s = nat[key].dropna()
        if s.empty:
            return None
        s.index = pd.to_datetime(s.index)
        return s.asfreq("MS")

    # EPH occupied population by branch (03_2_05) — quarterly, manual CSV.
    if source == "eph_manual":
        eph = _load_eph_ocupados()
        if eph is None or key not in eph.columns:
            return None
        s = eph[key].dropna()
        if s.empty:
            return None
        s.index = pd.to_datetime(s.index)
        return s

    df = panels.get(source)
    if df is None or df.empty:
        return None
    if source == "panel_curated":
        sub = df[df["series_uid"] == key]
    else:
        sub = df[df["series_name"] == key]
    if sub.empty:
        return None
    sub = sub[["date", "value", "freq"]].sort_values("date").drop_duplicates("date") \
        if "freq" in sub.columns \
        else sub[["date", "value"]].sort_values("date").drop_duplicates("date")
    s = sub.set_index("date")["value"]
    s.index = pd.to_datetime(s.index)

    # Quarterly series: keep only quarter-end observations in the monthly grid.
    # Non-quarter months are NaN so the Kalman filter interpolates naturally
    # and log-diff is computed against the true prior quarter (not a filled copy).
    if "freq" in sub.columns and sub["freq"].iloc[0] == "Q":
        s_q = s.resample("QE").last()
        # Quarter-end (e.g. 2020-03-31) → month-start of same month (2020-03-01)
        s_q.index = s_q.index.to_period("M").to_timestamp()
        monthly_idx = pd.date_range(s_q.index.min(), s_q.index.max(), freq="MS")
        s_monthly = s_q.reindex(monthly_idx)  # NaN for non-quarter months
        s_monthly.attrs["is_quarterly"] = True
        return s_monthly

    s_out = s.asfreq("MS")
    return s_out


def _deflate_series(s: pd.Series, ipc: pd.Series) -> pd.Series:
    """Deflate nominal series by IPC index. Returns real values."""
    ipc_aligned = ipc.reindex(s.index, method="ffill", limit=2)
    valid = s.notna() & ipc_aligned.notna()
    s_real = s.copy()
    s_real[valid] = s[valid] / ipc_aligned[valid] * 100
    return s_real


def _seasonal_adjust_log(s: pd.Series, label: str) -> tuple[pd.Series, bool]:
    """STL seasonal adjustment on the deflated level series.

    Operates in log space (log-level → STL → trend+resid → exp back to level).
    Returns the SA series in level space and a flag indicating success.

    Skipped if fewer than _MIN_SA_OBS positive observations (series too short
    for reliable decomposition — returns original with flag=False).
    """
    n_valid = (s > 0).sum() if s.notna().any() else 0
    if n_valid < _MIN_SA_OBS:
        return s, False

    log_s = np.log(s.where(s > 0))
    # STL requires no NaN: fill gaps with linear interpolation then endpoints
    log_filled = log_s.interpolate(method="linear").ffill().bfill()

    try:
        res = STL(log_filled, period=12, robust=True).fit()
        # SA = trend + residual (seasonal component removed)
        sa_log = pd.Series(res.trend + res.resid, index=log_filled.index, dtype=float)
        # Re-mask positions that were originally NaN
        sa_log[log_s.isna()] = np.nan
        sa = np.exp(sa_log)
        sa.name = s.name
        return sa, True
    except Exception as exc:
        logger.warning(f"STL failed for {label}: {exc}")
        return s, False


def _apply_transform(s: pd.Series, tcode: int) -> pd.Series:
    if tcode == 2:
        s_pos = s.where(s > 0)
        return np.log(s_pos).diff()
    elif tcode == 4:
        return s.diff()
    return s


def build_target() -> pd.DataFrame:
    """Quarterly VABk at constant 2004 prices, log-differenced.

    Kept as reference series (no longer the primary modeling target).
    The primary target is now target_pgb_annual.parquet from extract_pgb_sectoral.
    """
    panel = pd.read_parquet(CURATED / "series_panel.parquet")
    panel = panel[(panel["date"] >= DATE_MIN) & (panel["date"] <= DATE_MAX) & ~panel["is_error_token"]]
    target = panel[panel["series_uid"] == TARGET_UID].copy()
    if "freq" in target.columns:
        target = target[target["freq"] == "Q"]
    target = target[["date", "value"]]
    target = target.sort_values("date").drop_duplicates("date")
    target = target.set_index("date")
    target.index = pd.to_datetime(target.index)
    target.columns = ["pgb_level"]
    target.index = target.index.to_period("Q").to_timestamp("Q")
    target["pgb_growth"] = np.log(target["pgb_level"]).diff()
    logger.info(f"VABk quarterly reference: {len(target)} obs, {target.index.min()} → {target.index.max()}")
    return target


def build_indicators(panels: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build wide monthly indicator panel from the catalog."""
    ipc = _load_ipc_deflator()
    if ipc is not None:
        logger.info(f"IPC deflator: {len(ipc)} months, {ipc.index.min()} to {ipc.index.max()}")

    transform_meta = []
    series_list: list[pd.Series] = []

    for source, key, label, block, tcode, deflate in INDICATOR_CATALOG:
        if label in DROPPED_INDICATORS:
            logger.info(f"  DROPPED (low loading): {label}")
            continue
        s = _extract_series(panels, source, key)
        if s is None or s.dropna().empty:
            logger.warning(f"  MISSING: {source} | {key}  →  {label}")
            transform_meta.append({
                "label": label, "block": block, "source": source, "lookup_key": key,
                "transform_code": tcode, "deflated": deflate, "is_quarterly": False,
                "transform_name": {2: "log_diff", 4: "diff", 5: "level"}.get(tcode, "?"),
                "n_raw_obs": 0, "n_transformed_obs": 0,
                "date_min": None, "date_max": None,
            })
            continue

        is_quarterly = s.attrs.get("is_quarterly", False)
        n_raw = s.notna().sum()

        if deflate and ipc is not None:
            s = _deflate_series(s, ipc)

        # Seasonal adjustment: STL on log-level before log-diff.
        # Applied only to monthly tcode=2 series (log-diff candidates).
        # Quarterly series and tcode≠2 are skipped.
        sa_applied = False
        if APPLY_SEASONAL_ADJUSTMENT and tcode == 2 and not is_quarterly:
            s, sa_applied = _seasonal_adjust_log(s, label)

        # For quarterly series: diff over 3 months (Q_t vs Q_{t-1}) so we compare
        # each quarter-end observation to the actual prior quarter, not to a
        # forward-filled copy of the same value (which produced artificial zeros).
        if is_quarterly:
            if tcode == 2:
                s_pos = s.where(s > 0)
                s_t = np.log(s_pos).diff(3)
            elif tcode == 4:
                s_t = s.diff(3)
            else:
                s_t = s
        else:
            s_t = _apply_transform(s, tcode)

        s_t = _winsorize_series(s_t.dropna()).reindex(s_t.index)
        s_t.name = label
        series_list.append(s_t)

        tname_map = {2: "log_diff_q" if is_quarterly else "log_diff",
                     4: "diff_q" if is_quarterly else "diff",
                     5: "level"}
        transform_meta.append({
            "label": label, "block": block, "source": source, "lookup_key": key,
            "transform_code": tcode, "deflated": deflate,
            "is_quarterly": is_quarterly, "sa_applied": sa_applied,
            "transform_name": tname_map.get(tcode, "?"),
            "n_raw_obs": int(n_raw),
            "n_transformed_obs": int(s_t.notna().sum()),
            "date_min": s_t.first_valid_index(),
            "date_max": s_t.last_valid_index(),
        })

    if not series_list:
        logger.error("No indicators loaded. Check source panels and catalog.")
        return pd.DataFrame(), pd.DataFrame()

    wide = pd.concat(series_list, axis=1)
    common_idx = pd.date_range(start=wide.index.min(), end=wide.index.max(), freq="MS")
    wide = wide.reindex(common_idx)
    meta_df = pd.DataFrame(transform_meta)

    logger.info(f"Indicators: {wide.shape[1]} columns, {wide.shape[0]} months")
    logger.info("By block:")
    for blk, n in meta_df[meta_df["n_transformed_obs"] > 0].groupby("block").size().items():
        logger.info(f"  {blk:<28s}  {n} series")

    return wide, meta_df


def build_real_levels(panels: dict, ipc: pd.Series | None) -> pd.DataFrame:
    """Build wide monthly indicator panel at real/deflated level (no differences, no scaling)."""
    real_levels = {}
    for source, key, label, block, tcode, deflate in INDICATOR_CATALOG:
        if label in DROPPED_INDICATORS:
            continue
        s = _extract_series(panels, source, key)
        if s is None or s.dropna().empty:
            continue
        if deflate and ipc is not None:
            s_real = _deflate_series(s, ipc)
        else:
            s_real = s
        real_levels[label] = s_real
    df_real = pd.DataFrame(real_levels)
    df_real.index.name = "date"
    return df_real


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ANALYTICS.mkdir(parents=True, exist_ok=True)

    # Quarterly VABk — saved as reference only
    target_q = build_target()
    target_q.to_parquet(ANALYTICS / "target_vabk_q.parquet")
    target_q.to_csv(ANALYTICS / "target_vabk_q.csv")

    panels = _load_source_panels()
    logger.info(f"Loaded sources: {list(panels.keys())}")

    wide, meta = build_indicators(panels)
    wide.to_parquet(ANALYTICS / "indicators_m.parquet")
    wide.to_csv(ANALYTICS / "indicators_m.csv")
    meta.to_csv(ANALYTICS / "modeling_transforms.csv", index=False)
    logger.info(f"Saved indicators ({wide.shape}) and transforms ({len(meta)} rows)")

    # Save real levels for seasonality panel
    ipc = _load_ipc_deflator()
    real_df = build_real_levels(panels, ipc)
    real_df.to_parquet(ANALYTICS / "indicators_real_level.parquet")
    real_df.to_csv(ANALYTICS / "indicators_real_level.csv")
    logger.info(f"Saved real levels for seasonality analysis ({real_df.shape})")

    # Calculate robust, clean lagged correlations using the stationary modeling grid
    from tdf_pipeline.analytics.correlations import compute_lagged_correlations
    logger.info("Computing robust, clean lagged correlations on stationary indicators_m grid...")
    corr_df = compute_lagged_correlations(wide, max_lag=12, transforms_df=meta)
    
    corr_path_pq = ANALYTICS / "lagged_correlations.parquet"
    corr_path_csv = ANALYTICS / "lagged_correlations.csv"
    corr_df.to_parquet(corr_path_pq, index=False)
    corr_df.to_csv(corr_path_csv, index=False)
    logger.info(f"Saved robust lagged correlations: {len(corr_df)} rows")

    # Annual PGB is produced by extract_pgb_sectoral.run()
    pgb_path = ANALYTICS / "target_pgb_annual.parquet"
    if not pgb_path.exists():
        logger.warning("target_pgb_annual.parquet not found. Run extract_pgb_sectoral first.")
    else:
        pgb = pd.read_parquet(pgb_path)
        logger.info(f"Annual PGB target: {len(pgb)} obs, {pgb.index.min().year}–{pgb.index.max().year}")


if __name__ == "__main__":
    run()
