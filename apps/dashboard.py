"""Streamlit Dashboard — TDF Economic Pipeline.

Dashboard interactivo para IMAEF, Índice de Difusión y Condicionantes Externos.

Run with:
    streamlit run apps/dashboard.py --server.headless true
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import streamlit as st

from tdf_pipeline.reporting.design_system import CUSTOM_CSS, render_chart_tooltip, GLOSSARY

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ANALYTICS = ROOT_DIR / "data" / "analytics"

st.set_page_config(
    page_title="Coyuntura TDF — Dashboard Económico",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ─── Global State ────────────────────────────────────────────────────────────

if "filters" not in st.session_state:
    st.session_state.filters = {
        "start_date": "2015-01-01",
        "end_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "show_factors": True,
        "show_annotations": True,
    }

if "data_mtime" not in st.session_state:
    st.session_state.data_mtime = {}


# ─── Auto-Refresh ────────────────────────────────────────────────────────────

def _get_data_mtimes() -> dict[str, float]:
    mtimes = {}
    if ANALYTICS.exists():
        for f in ANALYTICS.iterdir():
            if f.suffix in (".parquet", ".csv"):
                mtimes[f.name] = f.stat().st_mtime
    return mtimes


def check_data_refresh() -> bool:
    current_mtimes = _get_data_mtimes()
    stored = st.session_state.get("data_mtime", {})
    changed = any(
        fname not in stored or stored[fname] != mtime
        for fname, mtime in current_mtimes.items()
    )
    if changed:
        st.session_state.data_mtime = current_mtimes
        st.cache_data.clear()
        st.toast("Datos actualizados — recargando...", icon="🔄")
        time.sleep(0.5)
        st.rerun()
    return changed


# ─── Loaders ─────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def _load_file(filename: str) -> pd.DataFrame | None:
    for suffix in ["", ".parquet", ".csv"]:
        path = ANALYTICS / f"{filename}{suffix}"
        if path.exists():
            df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
            if len(df) > 0 and pd.api.types.is_datetime64_any_dtype(df.index):
                df.index = pd.to_datetime(df.index)
            return df
    return None


@st.cache_data(ttl=3600, show_spinner="Cargando IMAEF...")
def load_imaef() -> pd.DataFrame | None:
    df = _load_file("imaef_monthly")
    if df is not None:
        df.index = pd.to_datetime(df.index)
    return df


@st.cache_data(ttl=3600, show_spinner="Cargando índice de difusión...")
def load_diffusion() -> pd.DataFrame | None:
    df = _load_file("diffusion_index")
    if df is not None:
        df.index = pd.to_datetime(df.index)
    return df


@st.cache_data(ttl=3600, show_spinner="Cargando correlaciones...")
def load_correlations() -> pd.DataFrame | None:
    return _load_file("lagged_correlations")


@st.cache_data(ttl=3600, show_spinner="Cargando canales turismo...")
def load_tourism_channels() -> pd.DataFrame | None:
    return _load_file("tourism_transmission")


@st.cache_data(ttl=3600, show_spinner="Cargando contexto macro...")
def load_macro_context() -> pd.DataFrame | None:
    path = ROOT_DIR / "data" / "manual" / "macro_context.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["date"])
        df = df.set_index("date")
        df.index = pd.to_datetime(df.index)
        return df
    return None


@st.cache_data(ttl=3600, show_spinner="Cargando pesos...")
def load_block_weights() -> pd.DataFrame | None:
    return _load_file("imaef_block_weights")


@st.cache_data(ttl=3600, show_spinner="Cargando indicadores...")
def load_indicators() -> pd.DataFrame | None:
    df = _load_file("indicators_m")
    if df is not None:
        df.index = pd.to_datetime(df.index)
    return df


@st.cache_data(ttl=3600, show_spinner="Cargando indicadores reales...")
def load_real_levels() -> pd.DataFrame | None:
    df = _load_file("indicators_real_level")
    if df is not None:
        df.index = pd.to_datetime(df.index)
    return df


@st.cache_data(ttl=3600, show_spinner="Cargando VAR-IRF...")
def load_var_irf() -> pd.DataFrame | None:
    return _load_file("var_irf")


@st.cache_data(ttl=3600, show_spinner="Cargando nowcast...")
def load_nowcast() -> pd.DataFrame | None:
    return _load_file("vab_nowcast")


@st.cache_data(ttl=3600, show_spinner="Cargando news...")
def load_news() -> pd.DataFrame | None:
    return _load_file("nowcast_news")


@st.cache_data(ttl=3600, show_spinner="Cargando tabla de evaluación...")
def load_eval_table() -> pd.DataFrame | None:
    return _load_file("eval_table")


@st.cache_data(ttl=3600, show_spinner="Cargando transformaciones...")
def load_modeling_transforms() -> pd.DataFrame | None:
    return _load_file("modeling_transforms")


# ─── Sidebar ─────────────────────────────────────────────────────────────────

def render_sidebar() -> None:
    with st.sidebar:
        st.title("TDF Economic Pipeline")
        st.caption("Dashboard interactivo — Difusión & IMAEF")
        st.divider()

        st.subheader("Filtros Globales")
        start = st.date_input("Desde", value=pd.Timestamp("2015-01-01"), key="global_start")
        end = st.date_input("Hasta", value=pd.Timestamp.today(), key="global_end")
        st.session_state.filters["start_date"] = str(start)
        st.session_state.filters["end_date"] = str(end)
        st.session_state.filters["show_factors"] = st.toggle("Mostrar factores DFM", value=True)
        st.session_state.filters["show_annotations"] = st.toggle("Mostrar anotaciones macro", value=st.session_state.filters.get("show_annotations", True))

        st.divider()
        auto_refresh = st.toggle("Auto-refresh (30s)", value=False, key="auto_refresh")
        if auto_refresh:
            check_data_refresh()

        with st.expander("Glosario rápido"):
            q = st.text_input("Buscar término", key="glossary_search")
            items = {k: v for k, v in GLOSSARY.items()
                     if not q or q.lower() in k.lower() or q.lower() in v.lower()}
            for term, defn in list(items.items())[:6]:
                st.markdown(f"**{term}**: {defn}")
            if not items:
                st.caption("Sin resultados")

        st.divider()
        st.caption(f"Datos: `{ANALYTICS}`")
        st.caption("DFM: Mariano-Murasawa (2003)")
        st.caption("DI: Conference Board methodology")


# ─── KPI Cards — Difusión ────────────────────────────────────────────────────

_PHASE_LABEL = {
    "expansion":   "Expansión",
    "slowdown":    "Desaceleración",
    "recovery":    "Recuperación",
    "contraction": "Contracción",
}


def render_di_kpi_cards(di: pd.DataFrame) -> None:
    from tdf_pipeline.reporting.design_system import render_kpi_html

    complete = di[di["is_complete"]] if "is_complete" in di.columns else di
    if complete.empty:
        return
    last = complete.iloc[-1]

    sector_cfg = [
        ("di_global_3m",    "phase_global",    "DI Global"),
        ("di_demanda_3m",   "phase_demanda",   "Demanda Interna"),
        ("di_turismo_3m",   "phase_turismo",   "Turismo"),
        ("di_industria_3m", "phase_industria", "Industria"),
    ]
    cols = st.columns(4)
    for col, (di_col, phase_col, label) in zip(cols, sector_cfg):
        di_val = last.get(di_col, float("nan"))
        phase  = str(last.get(phase_col, "contraction"))
        is_ok  = (not pd.isna(di_val)) and float(di_val) >= 50
        val_str = f"{di_val:.0f}%" if not pd.isna(di_val) else "N/D"
        col.markdown(
            render_kpi_html(label, val_str, _PHASE_LABEL.get(phase, phase), is_ok),
            unsafe_allow_html=True,
        )


# ─── Main Page ───────────────────────────────────────────────────────────────

def main() -> None:
    render_sidebar()

    if not st.session_state.data_mtime:
        st.session_state.data_mtime = _get_data_mtimes()

    st.title("Coyuntura Económica — Tierra del Fuego")
    st.caption("Índice de Difusión Sectorial · IMAEF · Condicionantes Externos")

    # ── Panel Freshness Alert Banner ──────────────────────────────────────────
    try:
        ind = load_indicators()
        if ind is not None and not ind.empty:
            max_dt = ind.index.max()
            MONTHS_ES = {
                1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
                7: "Julio", 8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
            }
            max_date = f"{MONTHS_ES[max_dt.month]} {max_dt.year}"
            st.info(
                f"🔄 **Estado del Panel:** El mes más reciente con información cargada es **{max_date}**. "
                "Para ver alertas de publicaciones demoradas y sorpresas estadísticas de coyuntura, ingresá a la página **Frescura de Datos y Alertas** en la barra lateral."
            )
    except Exception:
        pass

    di = load_diffusion()
    imaef = load_imaef()

    # ── Sección principal: Índice de Difusión ─────────────────────────────────
    st.subheader("Índice de Difusión Sectorial")
    st.caption(
        "Fracción de indicadores con variación positiva por sector. "
        "Señal de ciclo empírica — sin supuestos de modelo. "
        "Umbral neutral: 50% · Suavizado: media móvil 3 meses."
    )

    if di is not None and not di.empty:
        from tdf_pipeline.reporting.charts import create_diffusion_chart, create_sector_heatmap

        render_di_kpi_cards(di)
        st.markdown("<br>", unsafe_allow_html=True)

        start_di = st.date_input("Desde", value=pd.Timestamp("2010-01-01"), key="di_start")
        fig_di = create_diffusion_chart(di, start_date=str(start_di))
        st.plotly_chart(fig_di, use_container_width=True)

        with st.expander("Heatmap histórico de fases por sector"):
            st.plotly_chart(create_sector_heatmap(di), use_container_width=True)

        complete = di[di["is_complete"]] if "is_complete" in di.columns else di
        with st.expander("Ver datos de difusión (últimos 36 meses)"):
            cols_show = [c for c in complete.columns if not c.startswith("phase")]
            st.dataframe(complete[cols_show].tail(36), use_container_width=True)

    else:
        st.warning(
            "No se encontró `diffusion_index.parquet`. "
            "Ejecutá `python -m tdf_pipeline.analytics.diffusion_index`."
        )

    # ── Boletín HTML ──────────────────────────────────────────────────────────
    latest_html = ROOT_DIR / "data" / "reports" / "boletin_latest.html"
    if latest_html.exists():
        with open(latest_html, "rb") as fh:
            html_bytes = fh.read()
        last_di_date = (
            di[di["is_complete"]].index[-1].strftime("%Y%m")
            if di is not None and "is_complete" in di.columns and di["is_complete"].any()
            else "latest"
        )
        st.download_button(
            label="Descargar Boletín de Coyuntura (HTML)",
            data=html_bytes,
            file_name=f"boletin_coyuntura_{last_di_date}.html",
            mime="text/html",
        )

    st.divider()

    # ── IMAEF — contexto histórico ────────────────────────────────────────────
    st.subheader("IMAEF — Contexto Histórico")
    st.caption(
        "Índice construido con DFM de bloque (k=3 factores). "
        "Se presenta como contexto estructural; el DI es la señal de coyuntura primaria."
    )

    if imaef is not None and not imaef.empty:
        from tdf_pipeline.reporting.charts import create_imaef_chart
        from tdf_pipeline.reporting.design_system import render_kpi_html

        last_imaef = imaef.iloc[-1]
        prev_imaef = imaef.iloc[-2] if len(imaef) > 1 else last_imaef
        mom = float(last_imaef.get("imaef_level", 0)) - float(prev_imaef.get("imaef_level", 0))
        c1, c2, _ = st.columns([1, 1, 2])
        c1.markdown(
            render_kpi_html("IMAEF Nivel", f'{last_imaef["imaef_level"]:.1f}',
                            f"{mom:+.1f} vs mes anterior", mom >= 0),
            unsafe_allow_html=True,
        )
        if "imaef_yoy" in last_imaef and pd.notna(last_imaef["imaef_yoy"]):
            yoy = float(last_imaef["imaef_yoy"])
            c2.markdown(
                render_kpi_html("IMAEF YoY", f"{yoy:+.2f}", "variación interanual", yoy >= 0),
                unsafe_allow_html=True,
            )

        col1, col2 = st.columns([3, 1])
        with col1:
            start_im = st.date_input("Desde", value=pd.Timestamp("2015-01-01"), key="imaef_start")
            end_im = st.date_input("Hasta", value=pd.Timestamp.today(), key="imaef_end")
        with col2:
            show_factors = st.toggle("Mostrar factores", value=st.session_state.filters["show_factors"])

        fig_imaef = create_imaef_chart(
            imaef, show_factors=show_factors,
            start_date=str(start_im), end_date=str(end_im),
        )
        st.plotly_chart(fig_imaef, use_container_width=True)

        with st.expander("Ver datos IMAEF"):
            st.dataframe(imaef.tail(24), use_container_width=True)
    else:
        st.info(
            "No se encontró `imaef_monthly.parquet`. "
            "Ejecutá `python scripts/run_monthly_cycle.py`."
        )

    st.divider()

    # ── Condicionantes Externos ───────────────────────────────────────────────
    _render_external_context_section(di)


def _render_external_context_section(di: pd.DataFrame | None) -> None:
    """Tipo de cambio, petróleo y canales de transmisión del turismo."""
    from tdf_pipeline.reporting.design_system import render_kpi_html

    st.subheader("Condicionantes Externos")
    st.caption(
        "Variables macro que condicionan la actividad de TDF: "
        "tipo de cambio real (competitividad turística), precio del petróleo (hidrocarburos), "
        "y canales de transmisión turismo→comercio."
    )

    macro = load_macro_context()
    channels = load_tourism_channels()

    # ── KPIs macro ────────────────────────────────────────────────────────────
    if macro is not None and not macro.empty:
        last_m = macro.iloc[-1]
        prev_m = macro.iloc[-2] if len(macro) > 1 else last_m
        cols = st.columns(3)

        if "tc_nominal" in macro.columns:
            tc = float(last_m["tc_nominal"])
            tc_prev = float(prev_m["tc_nominal"])
            dif = (tc - tc_prev) / tc_prev * 100
            cols[0].markdown(
                render_kpi_html("TC Nominal (ARS/USD)", f"${tc:,.0f}", f"{dif:+.1f}% mom", dif <= 0),
                unsafe_allow_html=True,
            )
        if "itcrm" in macro.columns:
            itcrm = float(last_m["itcrm"])
            itcrm_prev = float(prev_m["itcrm"])
            dif_itcrm = (itcrm - itcrm_prev) / itcrm_prev * 100
            cols[1].markdown(
                render_kpi_html("ITCRM (competitividad)", f"{itcrm:.1f}", f"{dif_itcrm:+.1f}% mom", dif_itcrm >= 0),
                unsafe_allow_html=True,
            )
        if "wti_usd" in macro.columns and pd.notna(last_m.get("wti_usd")):
            wti = float(last_m["wti_usd"])
            wti_prev = float(prev_m.get("wti_usd", wti))
            dif_wti = (wti - wti_prev) / max(wti_prev, 1) * 100
            cols[2].markdown(
                render_kpi_html("Precio WTI (USD/bbl)", f"${wti:.1f}", f"{dif_wti:+.1f}% mom", dif_wti >= 0),
                unsafe_allow_html=True,
            )
        st.markdown("<br>", unsafe_allow_html=True)

        # Gráfico TC real vs DI turismo
        if di is not None and "itcrm" in macro.columns and "di_turismo_3m" in di.columns:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            from tdf_pipeline.reporting.design_system import COLORS, base_layout

            combined = macro[["itcrm"]].join(di[["di_turismo_3m"]], how="inner").dropna()
            if not combined.empty:
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_trace(go.Scatter(
                    x=combined.index, y=combined["itcrm"], name="ITCRM",
                    line=dict(color=COLORS["primary"], width=2),
                    hovertemplate="%{x|%b %Y}<br>ITCRM: %{y:.1f}<extra></extra>",
                ), secondary_y=False)
                fig.add_trace(go.Scatter(
                    x=combined.index, y=combined["di_turismo_3m"], name="DI Turismo (3M)",
                    line=dict(color=COLORS["turismo"], width=2, dash="dash"),
                    hovertemplate="%{x|%b %Y}<br>DI Turismo: %{y:.0f}%<extra></extra>",
                ), secondary_y=True)
                fig = base_layout(fig, "ITCRM vs Difusión Turismo", height=380)
                fig.update_yaxes(title_text="ITCRM (Base dic-2001=100)", secondary_y=False)
                fig.update_yaxes(title_text="DI Turismo (%)", secondary_y=True)
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    "ITCRM alto → Argentina más barata en USD → turismo receptivo tiende a subir (lag ~2-3 meses)."
                )
    else:
        st.info(
            "Contexto macro no disponible. "
            "Ejecutá `python scripts/fetch_macro_context.py` para obtener TC real y WTI."
        )

    # ── Canales de transmisión turismo ────────────────────────────────────────
    if channels is not None and not channels.empty:
        st.markdown("**Canales de transmisión turismo → actividad local**")
        with st.expander("Ver correlaciones rezagadas turismo→comercio"):
            st.dataframe(
                channels.sort_values("correlation", ascending=False).head(20),
                use_container_width=True,
            )
    else:
        st.caption(
            "Canales de transmisión no calculados aún. "
            "Ejecutá `python -m tdf_pipeline.analytics.tourism_channels`."
        )


if __name__ == "__main__":
    main()
