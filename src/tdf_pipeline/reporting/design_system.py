"""Design system for TDF Economic Pipeline dashboard.

Colors, typography, CSS, KPI cards, and shared chart helpers.
"""
from __future__ import annotations

import pandas as pd

# ─── Spanish Label Mapping ───────────────────────────────────────────────────

LABEL_MAPPING = {
    "supermerc_ventas_total": "Ventas Totales Supermercados",
    "supermerc_almacen": "Ventas Supermercados: Almacén",
    "supermerc_carnes": "Ventas Supermercados: Carnes",
    "supermerc_limpieza_perfum": "Ventas Supermercados: Limpieza/Perfumería",
    "recaudacion_total": "Recaudación Tributaria Provincial",
    "salario_sector_comercio": "Salario Real Comercio",
    "salario_sector_manufactura": "Salario Real Manufactura",
    "construccion_permisos": "Permisos de Construcción",
    "depositos_bancarios": "Depósitos Bancarios Totales",
    "prestamos_bancarios": "Préstamos Bancarios Totales",
    "empleo_privado_total": "Empleo Privado Total Registrado",
    "empleo_comercio": "Empleo Registrado Comercio",
    "empleo_construccion": "Empleo Registrado Construcción",
    "empleo_transporte_comunicaciones": "Empleo Registrado Transporte/Comunicaciones",
    "empleo_industria_manufacturera": "Empleo Registrado Manufactura",
    "empleo_minas_canteras": "Empleo Registrado Minas/Canteras",
    "tasa_desocupacion": "Tasa de Desocupación",
    "aereo_ushuaia_desembarcados": "Pasajeros Aéreos Desembarcados (Ushuaia)",
    "aereo_ushuaia_embarcados": "Pasajeros Aéreos Embarcados (Ushuaia)",
    "pernoctaciones_ushuaia": "Pernoctaciones en Ushuaia",
    "frontera_total_movimientos": "Movimientos de Frontera Totales",
    "toh_ushuaia": "Tasa de Ocupación Hotelera (Ushuaia)",
    "habitaciones_ocupadas_ush": "Habitaciones Ocupadas (Ushuaia)",
    "top_ushuaia": "Tarifa Promedio Hotelera (Ushuaia)",
    "ind_electronica_televisores": "Producción TV (Industria Electrónica)",
    "ind_electronica_acondaire": "Producción Aire Acond. (Industria Electrónica)",
    "elec_grandes_demandas": "Consumo Eléctrico Grandes Demandas",
    "elec_medianas_demandas": "Consumo Eléctrico Medianas Demandas",
    "ind_personal_electronica": "Personal Ocupado Electrónica",
    "petroleo_crudo": "Producción de Petróleo Crudo",
    "combustibles_ventas": "Venta de Combustibles Totales",
    "combustibles_gasoil": "Venta de Gasoil",
    "empleo_salud": "Empleo Registrado Salud",
    "empleo_ensenanza": "Empleo Registrado Enseñanza",
    "tasa_empleo": "Tasa de Empleo",
    "depositos_publico": "Depósitos Bancarios Sector Público",
    "salario_sector_ensenanza": "Salario Real Enseñanza",
    "salario_sector_salud": "Salario Real Salud",
    "empleo_admin_publica": "Empleo Registrado Administración Pública",
    "empleo_rama_ensenanza": "Empleo EPH Enseñanza",
    "empleo_rama_salud": "Empleo EPH Salud",
}

def get_uid_to_name_mapping(transforms: pd.DataFrame | None = None) -> dict[str, str]:
    uid_to_name = {}
    if transforms is not None and not transforms.empty:
        for _, row in transforms.iterrows():
            lk = row.get("lookup_key")
            lbl = row.get("label")
            if pd.notna(lk) and pd.notna(lbl):
                mapped_val = LABEL_MAPPING.get(str(lbl), str(lbl).replace("_", " ").title())
                uid_to_name[str(lk)] = mapped_val
                uid_to_name[str(lbl)] = mapped_val
    return uid_to_name

def format_uid(uid: str, uid_to_name: dict[str, str] | None = None) -> str:
    uid_str = str(uid)
    if uid_to_name and uid_str in uid_to_name:
        return uid_to_name[uid_str]
    return LABEL_MAPPING.get(uid_str, uid_str.replace("_", " ").title())


# ─── Colors ──────────────────────────────────────────────────────────────────

COLORS = {
    "primary": "#2c5f8a",
    "primary_dark": "#1a3d5c",
    "secondary": "#e8a240",
    "demanda": "#1b9e77",
    "turismo": "#d95f02",
    "industria": "#7570b3",
    "positive": "#27ae60",
    "negative": "#e74c3c",
    "neutral": "#95a5a6",
}

FACTOR_COLORS = {
    "factor_demanda_interna": "#1b9e77",
    "factor_turismo": "#d95f02",
    "factor_industria_hidrocarburos": "#7570b3",
}

CHART_COLORS = ["#2c5f8a", "#1b9e77", "#d95f02", "#7570b3", "#e74c3c", "#27ae60", "#f39c12", "#3498db"]

TEMPLATE = "plotly_white"

# ─── Macro Events ────────────────────────────────────────────────────────────

MACRO_EVENTS: dict[str, str] = {
    "2020-03-01": "COVID-19: Inicio pandemia",
    "2020-03-20": "Aislamiento obligatorio (ASPO)",
    "2021-06-01": "Reapertura progresiva",
    "2021-11-01": "Fin ASPO, inicio transición",
    "2023-12-10": "Cambio de gobierno",
    "2024-01-01": "Ajuste macroeconómico",
    "2024-07-01": "Salida de recesión",
}

CHART_DESCRIPTIONS: dict[str, str] = {
    "imaef": "Índice mensual de actividad económica. Base 2004-2010 = 100. Los 3 factores muestran demanda interna, turismo e industria.",
    "diffusion_chart": "Fracción de indicadores con variación positiva por sector. Umbral neutral: 50%. Bandas: rojo (<40% contracción), amarillo (40-60% neutro), verde (>60% expansión).",
    "sector_heatmap": "Fase dominante por sector y año. Verde = expansión, amarillo = desaceleración, naranja = recuperación, rojo = contracción.",
    "tourism_channels": "Correlaciones rezagadas entre indicadores de turismo y actividad comercial. Mide el tiempo de transmisión del turismo al resto de la economía.",
    "heatmap": "Correlaciones entre indicadores. Rojo = negativa, Azul = positiva. Diagonal = 1 por definición.",
    "irf": "Respuesta de un indicador ante un shock de otro (método Jordà 2005). Banda sombreada = IC 90%.",
    "factor_contrib": "Cuánto aporta cada factor al IMAEF a lo largo del tiempo. Área apilada.",
    "model_comparison": "RMSFE: error cuadrático medio. Menor es mejor. El DFM debería ganar a los benchmarks.",
    "calendar": "Variación interanual por año y mes. Verde = crecimiento, Rojo = contracción.",
}

GLOSSARY: dict[str, str] = {
    "IMAEF": "Índice Mensual de Actividad Económica Fueguina. Equivalente provincial del EMAE nacional.",
    "VAB": "Valor Agregado Bruto. Medida de la producción de bienes y servicios de una economía.",
    "DFM": "Dynamic Factor Model. Modelo estadístico que extrae un factor común de múltiples indicadores.",
    "Nowcast": "Proyección en tiempo real de una variable económica antes de su publicación oficial.",
    "Índice de Difusión": "Fracción de indicadores del panel con variación positiva en un mes dado. Rango 0-100%. >60% = expansión, <50% = contracción. No requiere modelo estadístico.",
    "PGB": "Producto Geográfico Bruto. Equivalente provincial del PBI.",
    "IPIEC": "Índice Provincial de Indicadores Económicos de Coyuntura. Portal de datos de TDF.",
    "BEM": "Boletín Estadístico Mensual. Publicación histórica de datos económicos.",
    "PEP": "Panel de Estadísticas Provinciales.",
    "CE": "Cuadro de Entradas. Matriz insumo-producto provincial.",
    "RMSFE": "Root Mean Squared Forecast Error. Métrica de precisión de pronósticos.",
    "Bridge Equation": "Ecuación puente que relaciona indicadores mensuales con variable trimestral.",
    "Factor Block": "Grupo de indicadores que comparten un factor común (demanda, turismo, industria).",
}

# ─── CSS ─────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .viewerBadge_container__1QSob {display: none;}

    .kpi-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #6c757d;
        font-weight: 600;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #2c5f8a;
        line-height: 1.2;
    }
    .kpi-delta {
        font-size: 0.85rem;
        margin-top: 4px;
        font-weight: 500;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1a3d5c;
        padding-bottom: 8px;
        border-bottom: 2px solid #e9ecef;
        margin-bottom: 16px;
    }
    .info-card {
        background: #f8f9fa;
        border-left: 4px solid #2c5f8a;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }
    .alert-success {
        background: #e8f8ef;
        border-left: 4px solid #27ae60;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .alert-warning {
        background: #fef5e7;
        border-left: 4px solid #f39c12;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .alert-danger {
        background: #fdedec;
        border-left: 4px solid #e74c3c;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .chart-tooltip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-left: 8px;
        cursor: help;
    }
    .tooltip-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 18px;
        height: 18px;
        border-radius: 50%;
        background: #e9ecef;
        color: #6c757d;
        font-size: 11px;
        font-weight: 700;
        line-height: 1;
    }
    .tooltip-text {
        display: none;
        position: absolute;
        background: #1a3d5c;
        color: #fff;
        padding: 10px 14px;
        border-radius: 8px;
        font-size: 0.8rem;
        line-height: 1.4;
        max-width: 320px;
        z-index: 1000;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        margin-top: 4px;
    }
    .chart-tooltip:hover .tooltip-text {
        display: block;
    }
    .glossary-item {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .glossary-term {
        font-weight: 700;
        color: #2c5f8a;
        font-size: 0.9rem;
    }
    .glossary-def {
        color: #495057;
        font-size: 0.85rem;
        margin-top: 4px;
    }
    [data-testid="stMetricValue"] { font-size: 1.5rem !important; }
    [data-testid="stMetricLabel"] {
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Responsive Mobile */
    @media (max-width: 768px) {
        .kpi-card { padding: 14px 16px; }
        .kpi-value { font-size: 1.4rem; }
        .kpi-label { font-size: 0.65rem; }
        .info-card { padding: 12px 14px; }
        .tooltip-text { max-width: 240px; font-size: 0.75rem; }
        [data-testid="stMetricValue"] { font-size: 1.2rem !important; }
        [data-testid="stMetricLabel"] { font-size: 0.65rem !important; }
        .main .block-container { padding-top: 1rem; padding-left: 1rem; padding-right: 1rem; }
        h1 { font-size: 1.5rem !important; }
        h2 { font-size: 1.25rem !important; }
        h3 { font-size: 1.1rem !important; }
    }
    @media (max-width: 480px) {
        .kpi-card { padding: 10px 12px; }
        .kpi-value { font-size: 1.2rem; }
        .kpi-label { font-size: 0.6rem; }
        [data-testid="stMetricValue"] { font-size: 1rem !important; }
        h1 { font-size: 1.3rem !important; }
        h2 { font-size: 1.1rem !important; }
    }
</style>
"""

# ─── Helpers ─────────────────────────────────────────────────────────────────

import plotly.graph_objects as go


def base_layout(fig: go.Figure, title: str, height: int = 500) -> go.Figure:
    """Apply consistent layout to any Plotly figure."""
    fig.update_layout(
        title=title,
        template=TEMPLATE,
        height=height,
        font=dict(family="Inter, system-ui, sans-serif"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=30, t=60, b=50),
    )
    return fig


def hex_to_rgba(hex_color: str, alpha: float = 0.6) -> str:
    """Convert hex color (#RRGGBB) to rgba string."""
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})"


def render_kpi_html(label: str, value: str, delta: str = "", delta_positive: bool = True) -> str:
    """Generate HTML for a KPI card."""
    color = COLORS["positive"] if delta_positive else COLORS["negative"]
    delta_html = f'<div class="kpi-delta" style="color:{color}">{delta}</div>' if delta else ""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>"""


def render_chart_tooltip(chart_key: str) -> str:
    """Render a hoverable ? tooltip for a chart using CHART_DESCRIPTIONS."""
    desc = CHART_DESCRIPTIONS.get(chart_key, "")
    if not desc:
        return ""
    return f"""
    <span class="chart-tooltip">
        <span class="tooltip-icon">?</span>
        <span class="tooltip-text">{desc}</span>
    </span>"""


def render_glossary_html() -> str:
    """Render the full glossary as HTML cards."""
    items = "".join(
        f'<div class="glossary-item"><div class="glossary-term">{term}</div><div class="glossary-def">{defn}</div></div>'
        for term, defn in sorted(GLOSSARY.items())
    )
    return f"""
    <div style="display:grid; gap:8px;">
        {items}
    </div>"""


def lazy_chart_container(label: str, default_open: bool = False) -> "st.delta_generator.DeltaGenerator | None":
    """Return an expander for lazy-loading secondary charts.

    Use as context manager:
        with lazy_chart_container("Detalle"):
            st.plotly_chart(fig)
    """
    import streamlit as st
    return st.expander(label, expanded=default_open)
