"""Generador del Boletín Mensual de Coyuntura TDF.

Produce un HTML autocontenido con:
  - Índice de Difusión Sectorial (señal primaria)
  - IMAEF como contexto histórico
  - Top movers del panel de indicadores
  - Narrativa automática en español (f-strings, sin LLM)

Output: data/reports/boletin_YYYYMM.html + boletin_latest.html
"""
from __future__ import annotations

import datetime
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR  = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"
REPORTS   = ROOT_DIR / "data" / "reports"
TEMPLATES = ROOT_DIR / "templates"

# ─── Constantes de texto ─────────────────────────────────────────────────────

_PHASE_LABEL: dict[str, str] = {
    "expansion":   "Expansión",
    "slowdown":    "Desaceleración",
    "recovery":    "Recuperación",
    "contraction": "Contracción",
}
_PHASE_DESC: dict[str, str] = {
    "expansion":   "Amplia base de crecimiento (>60%)",
    "slowdown":    "Crecimiento pero con menor amplitud",
    "recovery":    "Tendencia alcista desde niveles bajos",
    "contraction": "Mayoría de indicadores cayendo",
}
_PHASE_CSS: dict[str, str] = {
    "expansion":   "positive",
    "slowdown":    "neutral",
    "recovery":    "neutral",
    "contraction": "negative",
}
_BLOCK_LABEL: dict[str, str] = {
    "demanda_interna":         "Demanda Interna",
    "turismo":                 "Turismo",
    "industria_hidrocarburos": "Industria",
    "unknown":                 "Otros",
}
_MES_ES: dict[int, str] = {
    1: "enero",    2: "febrero",   3: "marzo",     4: "abril",
    5: "mayo",     6: "junio",     7: "julio",     8: "agosto",
    9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre",
}


# ─── Narrativa automática ─────────────────────────────────────────────────────

def _build_sintesis(last_di: pd.Series, best_sector: str, worst_sector: str) -> str:
    """Párrafo narrativo generado con f-strings. Sin LLM."""
    phase = str(last_di.get("phase_global", "contraction"))
    _di3m = last_di.get("di_global_3m")
    di = (
        float(_di3m) if _di3m is not None and not pd.isna(_di3m)
        else float(last_di.get("di_global", 50.0))
    )
    n_pos = int(last_di.get("n_positive", 0))
    n_tot = int(last_di.get("n_total", 0))
    phase_text = _PHASE_LABEL.get(phase, "contracción").lower()

    trend_map = {
        "expansion":   "El crecimiento es amplio y sincronizado entre sectores.",
        "slowdown":    "La expansión se sostiene aunque con menor amplitud que meses anteriores.",
        "recovery":    (
            "Se observan señales de recuperación tras un período de debilidad, "
            "aunque todavía no alcanzan la mayoría de indicadores."
        ),
        "contraction": "La contracción es generalizada en la mayor parte del panel de indicadores.",
    }
    trend_text = trend_map.get(phase, trend_map["contraction"])

    best_label  = _BLOCK_LABEL.get(best_sector,  best_sector)
    worst_label = _BLOCK_LABEL.get(worst_sector, worst_sector)

    return (
        f"La economía de Tierra del Fuego se encontró en fase de {phase_text}. "
        f"El Índice de Difusión global se ubicó en {di:.0f}%, indicando que "
        f"{n_pos} de los {n_tot} indicadores del panel mostraron variaciones positivas "
        f"respecto al período anterior. {trend_text} "
        f"El sector con mayor amplitud de crecimiento fue {best_label}, "
        f"mientras que {worst_label} mostró la señal más débil."
    )


# ─── Generador principal ──────────────────────────────────────────────────────

def generate_html_boletin(report_date: pd.Timestamp | None = None) -> Path | None:
    """Genera el boletín HTML autocontenido del mes.

    Inputs:
        data/analytics/diffusion_index.parquet  (señal primaria)
        data/analytics/imaef_monthly.parquet    (contexto histórico)
        data/analytics/indicators_m.parquet     (top movers)
        data/analytics/modeling_transforms.csv  (metadatos)

    Outputs:
        data/reports/boletin_YYYYMM.html
        data/reports/boletin_latest.html
    """
    from tdf_pipeline.reporting.charts import create_diffusion_chart, create_imaef_chart
    from tdf_pipeline.analytics.diffusion_index import top_movers

    di_path    = ANALYTICS / "diffusion_index.parquet"
    imaef_path = ANALYTICS / "imaef_monthly.parquet"

    if not di_path.exists():
        logger.warning("diffusion_index.parquet no encontrado — corré diffusion_index.run() primero.")
        return None
    if not imaef_path.exists():
        logger.warning("imaef_monthly.parquet no encontrado — corré el pipeline DFM primero.")
        return None

    di_df = pd.read_parquet(di_path)
    di_df.index = pd.to_datetime(di_df.index)
    imaef = pd.read_parquet(imaef_path)
    imaef.index = pd.to_datetime(imaef.index)

    complete = di_df[di_df["is_complete"]] if "is_complete" in di_df.columns else di_df
    if complete.empty:
        logger.warning("No hay meses completos en diffusion_index — nada que reportar.")
        return None

    last = complete.iloc[-1]
    report_ts  = report_date or last.name
    periodo_str = f"{_MES_ES[report_ts.month].capitalize()} {report_ts.year}"
    periodo_iso = report_ts.strftime("%Y%m")

    # ── Tabla sectorial ────────────────────────────────────────────────────────
    sector_rows = []
    for col_di, col_phase, label in [
        ("di_demanda_3m",   "phase_demanda",   "Demanda Interna"),
        ("di_turismo_3m",   "phase_turismo",   "Turismo"),
        ("di_industria_3m", "phase_industria", "Industria / Hidrocarburos"),
    ]:
        di_val = float(last.get(col_di, float("nan")))
        phase  = str(last.get(col_phase, "contraction"))
        n_col  = col_di.replace("di_", "n_").replace("_3m", "")
        np_col = "n_positive_" + n_col.replace("n_", "")
        sector_rows.append({
            "label":       label,
            "di":          di_val,
            "phase":       phase,
            "phase_label": _PHASE_LABEL.get(phase, phase),
            "n_total":     int(last.get(n_col, 0)),
            "n_positive":  int(last.get(np_col, 0)),
        })

    # ── Mejor / peor sector ────────────────────────────────────────────────────
    valid_sectors = [
        (s["di"], s["label"].lower().split("/")[0].strip(), s["label"])
        for s in sector_rows if s["di"] == s["di"]
    ]
    if valid_sectors:
        valid_sectors.sort(key=lambda x: x[0], reverse=True)
        best_sector  = valid_sectors[0][1].replace(" ", "_")
        best_di      = valid_sectors[0][0]
        best_label   = valid_sectors[0][2]
        worst_sector = valid_sectors[-1][1].replace(" ", "_")
    else:
        best_sector = worst_sector = "desconocido"
        best_di     = float("nan")
        best_label  = ""

    # ── IMAEF nivel ───────────────────────────────────────────────────────────
    imaef_level = float(imaef["imaef_level"].iloc[-1]) if "imaef_level" in imaef.columns else 0.0

    # ── Top movers ────────────────────────────────────────────────────────────
    ind_path  = ANALYTICS / "indicators_m.parquet"
    meta_path = ANALYTICS / "modeling_transforms.csv"
    top_rising_rows: list[dict] = []
    top_falling_rows: list[dict] = []
    if ind_path.exists() and meta_path.exists():
        try:
            indicators = pd.read_parquet(ind_path)
            meta = pd.read_csv(meta_path)
            movers = top_movers(indicators, meta, n_months=1, top_n=3)
            max_val = max(
                movers["rising"]["value"].abs().max()  if not movers["rising"].empty  else 1.0,
                movers["falling"]["value"].abs().max() if not movers["falling"].empty else 1.0,
                1.0,
            )
            from tdf_pipeline.reporting.design_system import format_uid

            for _, row in movers["rising"].iterrows():
                top_rising_rows.append({
                    "label":       format_uid(str(row["label"]))[:35],
                    "value":       float(row["value"]),
                    "block_label": _BLOCK_LABEL.get(str(row["block"]), str(row["block"])),
                    "pct_width":   int(abs(float(row["value"])) / max_val * 60),
                })
            for _, row in movers["falling"].iterrows():
                top_falling_rows.append({
                    "label":       format_uid(str(row["label"]))[:35],
                    "value":       float(row["value"]),
                    "block_label": _BLOCK_LABEL.get(str(row["block"]), str(row["block"])),
                    "pct_width":   int(abs(float(row["value"])) / max_val * 60),
                })
        except Exception as exc:
            logger.warning("top_movers falló: %s", exc)

    # ── Gráficos Plotly ────────────────────────────────────────────────────────
    fig_di    = create_diffusion_chart(di_df, start_date="2010-01-01")
    fig_imaef = create_imaef_chart(imaef, show_factors=True)
    div_di    = fig_di.to_html(full_html=False, include_plotlyjs=False)
    div_imaef = fig_imaef.to_html(full_html=False, include_plotlyjs=False)

    # ── Contexto y narrativa ──────────────────────────────────────────────────
    _di3m = last.get("di_global_3m")
    di_global_val = (
        float(_di3m) if _di3m is not None and not pd.isna(_di3m)
        else float(last.get("di_global", 50.0))
    )
    phase_global = str(last.get("phase_global", "contraction"))
    sintesis = _build_sintesis(last, best_sector, worst_sector)

    # ── Renderizado Jinja2 ────────────────────────────────────────────────────
    try:
        from jinja2 import Environment, FileSystemLoader
        env  = Environment(loader=FileSystemLoader(str(TEMPLATES)))
        tmpl = env.get_template("boletin_coyuntura.html.j2")
    except Exception as exc:
        logger.error("Jinja2 template render falló: %s", exc)
        return None

    context = {
        "periodo":            periodo_str,
        "periodo_iso":        periodo_iso,
        "generated_at":       datetime.datetime.now().strftime("%d/%m/%Y %H:%M"),
        "di_global":          di_global_val,
        "phase_global":       phase_global,
        "phase_global_label": _PHASE_LABEL.get(phase_global, phase_global),
        "phase_global_desc":  _PHASE_DESC.get(phase_global, ""),
        "phase_global_css":   _PHASE_CSS.get(phase_global, "neutral"),
        "n_positive":         int(last.get("n_positive", 0)),
        "n_total":            int(last.get("n_total", 0)),
        "imaef_level":        imaef_level,
        "best_sector":        best_sector,
        "best_sector_label":  best_label,
        "best_di":            best_di,
        "worst_sector":       worst_sector,
        "sintesis":           sintesis,
        "sectors":            sector_rows,
        "top_rising":         top_rising_rows,
        "top_falling":        top_falling_rows,
        "div_di":             div_di,
        "div_imaef":          div_imaef,
    }

    html = tmpl.render(**context)

    REPORTS.mkdir(parents=True, exist_ok=True)
    out_path    = REPORTS / f"boletin_{periodo_iso}.html"
    latest_path = REPORTS / "boletin_latest.html"
    out_path.write_text(html, encoding="utf-8")
    latest_path.write_text(html, encoding="utf-8")

    logger.info("Boletín HTML guardado: %s", out_path)
    return out_path


def run() -> None:
    """Entrypoint para llamada desde run_monthly_cycle.py."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    generate_html_boletin()


if __name__ == "__main__":
    run()
