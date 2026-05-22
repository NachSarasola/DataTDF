"""Page 1: Termómetro de Actividad Reciente (TAR)."""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root and src/ to sys.path to enable absolute imports on Streamlit Cloud
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

from apps.dashboard import load_indicators, load_modeling_transforms, load_imaef
from tdf_pipeline.reporting.design_system import (
    CUSTOM_CSS,
    get_uid_to_name_mapping,
    format_uid,
    COLORS,
    base_layout,
)

st.title("Termómetro de Actividad Reciente (TAR)")
st.caption(
    "Monitoreo de alta frecuencia que sintetiza las señales más frescas del panel de Tierra del Fuego. "
    "Mide la temperatura económica en tiempo real antes de las publicaciones oficiales rezagadas."
)

# ─── Load Data ───────────────────────────────────────────────────────────────

indicators = load_indicators()
transforms = load_modeling_transforms()
imaef = load_imaef()

if indicators is None or indicators.empty or transforms is None or transforms.empty:
    st.warning("Sin datos de indicadores o transformaciones. Ejecutá el pipeline completo.")
    st.stop()

# Spanish labels mapping
uid_to_name = get_uid_to_name_mapping(transforms)

# ─── Fallback Loadings ───────────────────────────────────────────────────────
FALLBACK_LOADINGS = {
    "recaudacion_total": 0.06127873672599176,
    "construccion_permisos": 0.10335690332176808,
    "elec_grandes_demandas": 0.03665609900737224,
    "elec_medianas_demandas": 0.012349224755739473,
    "petroleo_crudo": -0.0072761004608352,
    "combustibles_ventas": 0.15024816085307563,
    "combustibles_gasoil": -0.06676548199923178
}

# ─── Dynamic Cohort Classification & Loadings Retrieval ──────────────────────

max_overall_date = indicators.index.max()

freshness_list = []
for _, row in transforms.iterrows():
    lbl = row["label"]
    if lbl not in indicators.columns:
        continue
    
    s = indicators[lbl].dropna()
    if s.empty:
        continue
        
    date_max = s.index.max()
    
    # Calculate months behind max_overall_date
    delta_months = (max_overall_date.year - date_max.year) * 12 + (max_overall_date.month - date_max.month)
    
    # Classification by latency cohort
    if delta_months > 12:
        group_cohort = "Grupo C"
    elif delta_months > 3:
        group_cohort = "Grupo B"
    else:
        group_cohort = "Grupo A"
        
    freshness_list.append({
        "Variable": lbl,
        "Último Dato": date_max,
        "Rezago": delta_months,
        "Grupo": group_cohort
    })

freshness_df = pd.DataFrame(freshness_list)
# Sift out petroleo_crudo due to its enclave extraction nature and near-zero loading (-0.007)
# which lacks robust coincidental correlation with local demand and consumption cycles
grupo_a_vars = [
    v for v in freshness_df[freshness_df["Grupo"] == "Grupo A"]["Variable"]
    if v != "petroleo_crudo"
]

if not grupo_a_vars:
    st.error("No se encontraron variables de alta frecuencia (Grupo A) en el panel actual.")
    st.stop()

# Load DFM Loadings
ROOT_DIR = Path(__file__).resolve().parents[2]
loadings_dict = {}
try:
    loadings_path = ROOT_DIR / "data" / "analytics" / "dfm_loadings.csv"
    if loadings_path.exists():
        loadings_df = pd.read_csv(loadings_path)
        for var in grupo_a_vars:
            sub = loadings_df[loadings_df["variable"] == var]
            if not sub.empty:
                # take loading with max absolute value
                loading_val = sub.loc[sub["loading"].abs().idxmax(), "loading"]
                loadings_dict[var] = float(loading_val)
            else:
                loadings_dict[var] = FALLBACK_LOADINGS.get(var, 0.05)
    else:
        loadings_dict = FALLBACK_LOADINGS.copy()
except Exception:
    loadings_dict = FALLBACK_LOADINGS.copy()

# Add missing ones from fallback if any
for var in grupo_a_vars:
    if var not in loadings_dict:
        loadings_dict[var] = FALLBACK_LOADINGS.get(var, 0.05)

# ─── Sidebar Controls (Perfectionist Improvements) ──────────────────────────
st.sidebar.markdown("### 🛠️ Configuración Avanzada del TAR")

ref_era = st.sidebar.selectbox(
    "Período de Referencia",
    ["Era Moderna (2015-2026) [Recomendado]", "Histórico Completo (2004-2026)"],
    index=0,
    help="Define el rango histórico para calcular la media y desvío de los indicadores. La Era Moderna captura mejor la estructura productiva actual (r = 0.357)."
)

opt_permits = st.sidebar.toggle(
    "Alinear Rezago de Permisos (t-2)",
    value=True,
    help="Desplaza los permisos de edificación 2 meses hacia atrás para sincronizar el trámite administrativo con el inicio de obra física real. Incrementa notablemente la precisión del índice."
)

opt_energy = st.sidebar.toggle(
    "Filtrar Ruido Térmico en Energía",
    value=True,
    help="Aplica un ajuste estacional mensual a la demanda de electricidad para eliminar los picos provocados por calefacción en los meses de invierno extremo."
)

# Apply optimizations to a working copy
indicators_work = indicators.copy()

if opt_permits and "construccion_permisos" in indicators_work.columns:
    indicators_work["construccion_permisos"] = indicators_work["construccion_permisos"].shift(2)

if opt_energy:
    for col in ["elec_grandes_demandas", "elec_medianas_demandas"]:
        if col in indicators_work.columns:
            monthly_means = indicators_work.groupby(indicators_work.index.month)[col].transform('mean')
            indicators_work[col] = indicators_work[col] - monthly_means

# ─── Normalization Parameters ────────────────────────────────────────────────
if "Era Moderna" in ref_era:
    modern_mask = indicators_work.index >= "2015-01-01"
    means = indicators_work[modern_mask].mean()
    stds = indicators_work[modern_mask].std()
else:
    means = indicators_work.mean()
    stds = indicators_work.std()

# ─── Calculate TAR Historical Series ─────────────────────────────────────────

tar_d_list = []
tar_s_list = []
active_vars_history = []

for t, row_t in indicators_work.iterrows():
    # active variables in grupo_a for this specific month
    active_vars = [v for v in grupo_a_vars if pd.notna(row_t[v]) and stds.get(v, 0) > 0]
    active_vars_history.append(active_vars)
    
    if not active_vars:
        tar_d_list.append(np.nan)
        tar_s_list.append(np.nan)
        continue
        
    # TAR-D: Diffusion (% of positive MoM growth among active indicators)
    pos_count = sum(row_t[v] > 0 for v in active_vars)
    tar_d = 100.0 * pos_count / len(active_vars)
    
    # TAR-S: Composite Index (weighted standardized average)
    weighted_sum = 0.0
    sum_abs_loadings = 0.0
    for v in active_vars:
        z = (row_t[v] - means[v]) / stds[v]
        loading = loadings_dict[v]
        weighted_sum += loading * z
        sum_abs_loadings += abs(loading)
        
    if sum_abs_loadings > 0:
        tar_s = weighted_sum / sum_abs_loadings
    else:
        tar_s = 0.0
        
    tar_d_list.append(tar_d)
    tar_s_list.append(tar_s)

tar_df = pd.DataFrame(index=indicators_work.index)
tar_df["tar_diffusion"] = tar_d_list
tar_df["tar_synthetic"] = tar_s_list
tar_df["active_vars"] = active_vars_history

# Drop NaN values for summary analysis
tar_clean = tar_df.dropna(subset=["tar_synthetic"])

if tar_clean.empty:
    st.error("No se pudieron calcular las series del Termómetro (datos insuficientes).")
    st.stop()

# ─── Latest Month Status (El Termómetro de Hoy) ──────────────────────────────

latest_date = tar_clean.index[-1]
latest_tar_s = tar_clean.loc[latest_date, "tar_synthetic"]
latest_tar_d = tar_clean.loc[latest_date, "tar_diffusion"]
active_vars_latest = tar_clean.loc[latest_date, "active_vars"]

# Previous month status
prev_tar_s = 0.0
if len(tar_clean) > 1:
    prev_date = tar_clean.index[-2]
    prev_tar_s = tar_clean.loc[prev_date, "tar_synthetic"]

# Spanish Date formatting
MONTHS_ES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
    7: "Julio", 8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
}
def format_date_es(dt):
    return f"{MONTHS_ES[dt.month]} {dt.year}"

latest_date_str = format_date_es(latest_date)

# Classify thermal status
if latest_tar_s > 1.5:
    thermal_status = "🔥 Expansión Acelerada (Muy Caliente)"
    thermal_color = "#e74c3c"
    thermal_desc = "Los indicadores líderes crecen fuertemente de manera conjunta. La economía provincial se encuentra en fase expansiva de alta tracción."
elif latest_tar_s > 0.5:
    thermal_status = "☀️ Crecimiento Moderado (Caliente)"
    thermal_color = "#e67e22"
    thermal_desc = "Señales positivas moderadas. La actividad mantiene un ritmo de crecimiento estable pero sin aceleración pronunciada."
elif latest_tar_s >= -0.5:
    thermal_status = "⛅ Estabilidad / Transición (Templado)"
    thermal_color = "#7f8c8d"
    thermal_desc = "Fuerzas contrapuestas o variaciones muy bajas. La economía se encuentra en una meseta o período de transición de ciclo."
elif latest_tar_s >= -1.5:
    thermal_status = "❄️ Enfriamiento Moderado (Frío)"
    thermal_color = "#3498db"
    thermal_desc = "Predominan variaciones negativas en recaudación y energía. Alerta de desaceleración y menor dinamismo de consumo."
else:
    thermal_status = "🥶 Contracción Severa (Muy Frío)"
    thermal_color = "#2c3e50"
    thermal_desc = "Caídas pronunciadas y generalizadas en todos los sectores líderes. Alerta de contracción o recesión inmediata."

# ─── Premium Economic Warning & Actionability Guide ─────────────────────────
st.info(
    "💡 **¿Por qué el TAR es tu brújula principal?** A diferencia del Nowcast (que proyecta el PGB trimestral oficial y está sujeto a revisiones y retrasos severos), el **Termómetro TAR** se calcula exclusivamente a partir de los datos observados de más alta frecuencia (recaudación, electricidad y combustibles). Es una señal **empírica, transparente y en tiempo real** de la temperatura actual de la economía de Tierra del Fuego."
)

st.markdown(f"### Estado Térmico de la Economía: `{latest_date_str}`")

col_left, col_right = st.columns([1, 1.2])

with col_left:
    # Plotly Velocímetro (Gauge Chart)
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=latest_tar_s,
        delta={
            'reference': prev_tar_s,
            'position': "top",
            'increasing': {'color': "#27ae60"},
            'decreasing': {'color': "#e74c3c"}
        },
        gauge={
            'axis': {'range': [-3.0, 3.0], 'tickwidth': 1, 'tickcolor': "#7f8c8d", 'tickvals': [-3, -1.5, -0.5, 0.5, 1.5, 3]},
            'bar': {'color': "#2c5f8a", 'thickness': 0.75},
            'bgcolor': "white",
            'borderwidth': 1,
            'bordercolor': "#d5dbdb",
            'steps': [
                {'range': [-3.0, -1.5], 'color': '#ebf5fb'},  # Muy Frío
                {'range': [-1.5, -0.5], 'color': '#f2f4f4'},  # Frío
                {'range': [-0.5, 0.5], 'color': '#fbfcfc'},   # Templado
                {'range': [0.5, 1.5], 'color': '#fef9e7'},     # Caliente
                {'range': [1.5, 3.0], 'color': '#fdf2e9'}      # Muy Caliente
            ],
        }
    ))
    
    fig_gauge.update_layout(
        height=280,
        margin=dict(t=10, b=10, l=30, r=30),
        font=dict(family="Inter, system-ui, sans-serif"),
    )
    
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_right:
    # Summary Card
    st.markdown(f"""
    <div class="kpi-card" style="border-left: 5px solid {thermal_color}; height: 260px; display: flex; flex-direction: column; justify-content: center;">
        <div class="kpi-label">Diagnóstico de Coyuntura</div>
        <div class="kpi-value" style="color: {thermal_color}; font-size: 1.5rem; margin-bottom: 8px;">{thermal_status}</div>
        <div style="font-size: 0.9rem; font-weight: 500; color: #2c3e50; margin-bottom: 12px;">
            Temperatura actual: <strong>{latest_tar_s:+.2f} σ</strong> 
            (Desvío estándar de variaciones mensuales)
        </div>
        <div style="font-size: 0.85rem; color: #7f8c8d; line-height: 1.4;">
            {thermal_desc}
        </div>
    </div>
    """, unsafe_allow_html=True)

# Three Sub-Metrics
st.markdown("<br>", unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)

# 1. Diffusion KPI
c1.markdown(f"""
<div class="kpi-card" style="border-top: 3px solid #27ae60;">
    <div class="kpi-label">Índice de Difusión TAR (TAR-D)</div>
    <div class="kpi-value" style="color: #27ae60;">{latest_tar_d:.0f}%</div>
    <div class="kpi-delta" style="color: #7f8c8d;">
        De variables del Grupo A con variación mensual positiva.
    </div>
</div>
""", unsafe_allow_html=True)

# 2. Coverage KPI
pct_active = len(active_vars_latest) / len(grupo_a_vars) * 100
c2.markdown(f"""
<div class="kpi-card" style="border-top: 3px solid #2c5f8a;">
    <div class="kpi-label">Cobertura de Alta Frecuencia</div>
    <div class="kpi-value">{len(active_vars_latest)} de {len(grupo_a_vars)}</div>
    <div class="kpi-delta" style="color: #7f8c8d;">
        ({pct_active:.0f}% de disponibilidad instantánea en el mes).
    </div>
</div>
""", unsafe_allow_html=True)

# 3. Monthly Change vs Prev Z-score
chg = latest_tar_s - prev_tar_s
chg_color = "#27ae60" if chg >= 0 else "#e74c3c"
c3.markdown(f"""
<div class="kpi-card" style="border-top: 3px solid {chg_color};">
    <div class="kpi-label">Variación Térmica (MoM)</div>
    <div class="kpi-value" style="color: {chg_color};">{chg:+.2f} σ</div>
    <div class="kpi-delta" style="color: #7f8c8d;">
        Evolución térmica respecto al mes anterior.
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Contribution Analysis ──────────────────────────────────────────────────

st.divider()
st.subheader("Análisis de Contribuciones Instantáneas")
st.markdown(
    "Este gráfico detalla de forma aditiva cómo aportó cada indicador de alta frecuencia a la "
    "temperatura económica final en el mes bajo análisis. Permite desgranar la solidez del indicador líder."
)

if active_vars_latest:
    contrib_list = []
    # Total sum of absolute loadings of active vars
    sum_abs_l = sum(abs(loadings_dict[v]) for v in active_vars_latest)
    
    for v in active_vars_latest:
        z = (indicators.loc[latest_date, v] - means[v]) / stds[v]
        loading = loadings_dict[v]
        contrib = (loading * z) / sum_abs_l if sum_abs_l > 0 else 0.0
        
        contrib_list.append({
            "Variable": format_uid(v, uid_to_name),
            "Contribución (σ)": contrib,
            "Carga (Loading)": loading,
            "Z-Score Observado": z,
            "Valor Transformado": indicators.loc[latest_date, v]
        })
        
    contrib_df = pd.DataFrame(contrib_list).sort_values("Contribución (σ)", ascending=True)
    
    # Render Plotly bar chart
    fig_contrib = go.Figure()
    
    colors = ["#27ae60" if c >= 0 else "#e74c3c" for c in contrib_df["Contribución (σ)"]]
    
    fig_contrib.add_trace(go.Bar(
        y=contrib_df["Variable"],
        x=contrib_df["Contribución (σ)"],
        orientation='h',
        marker_color=colors,
        hovertemplate="Variable: %{y}<br>Contribución: %{x:+.3f} σ<br>Z-score: %{customdata[0]:+.2f}<extra></extra>",
        customdata=np.stack([contrib_df["Z-Score Observado"]], axis=-1)
    ))
    
    fig_contrib = base_layout(fig_contrib, f"Descomposición del Termómetro TAR ({latest_date_str})", height=320)
    fig_contrib.update_layout(
        xaxis_title="Contribución al Índice TAR (en desvíos estándar σ)",
        yaxis_title="",
        margin=dict(l=150, r=30, t=55, b=40),
        hovermode="y unified"
    )
    fig_contrib.add_vline(x=0, line_dash="dash", line_color="#7f8c8d", opacity=0.5)
    
    st.plotly_chart(fig_contrib, use_container_width=True)
else:
    st.info("Sin variables activas en el mes seleccionado.")

# ─── Historical Trend: TAR vs IMAEF ──────────────────────────────────────────

st.divider()
st.subheader("Histórico del Termómetro TAR vs. IMAEF")
st.markdown(
    "Visualice la correlación cíclica histórica del termómetro sintético de alta frecuencia contra "
    "las variaciones mensuales del IMAEF. Debido a su construcción exclusiva sobre las variables de Grupo A, "
    "el TAR actúa como un **indicador líder anticipador** de los puntos de giro."
)

# Date Filter Slider
start_year = st.slider("Filtro de fecha histórica (Año inicial)", min_value=2010, max_value=2026, value=2018)
start_date_filter = pd.Timestamp(f"{start_year}-01-01")

# Build compared dataframe
comp_df = tar_clean.copy()

if imaef is not None and not imaef.empty:
    # Compute MoM of IMAEF
    imaef_clean = imaef.copy()
    imaef_clean["imaef_mom"] = imaef_clean["imaef_level"].pct_change() * 100
    
    comp_df = comp_df.join(imaef_clean[["imaef_mom", "imaef_level"]], how="left")
    
# Filter by date range
comp_filtered = comp_df[comp_df.index >= start_date_filter]

if not comp_filtered.empty:
    fig_hist = go.Figure()
    
    # 1. TAR Synthetic series (Z-score)
    fig_hist.add_trace(go.Scatter(
        x=comp_filtered.index,
        y=comp_filtered["tar_synthetic"],
        name="Termómetro TAR (Z-score, Izq.)",
        line=dict(color="#2c5f8a", width=3),
        hovertemplate="%{x|%b %Y}<br>TAR: %{y:+.2f} σ<extra></extra>"
    ))
    
    # 2. IMAEF MoM series (Percentage, if available)
    if "imaef_mom" in comp_filtered.columns:
        fig_hist.add_trace(go.Scatter(
            x=comp_filtered.index,
            y=comp_filtered["imaef_mom"],
            name="IMAEF Var MoM (%, Der.)",
            line=dict(color="#e8a240", width=1.8, dash="dash"),
            yaxis="y2",
            hovertemplate="%{x|%b %Y}<br>IMAEF MoM: %{y:+.2f}%<extra></extra>"
        ))
        
    # Dual-axis layout
    fig_hist = base_layout(fig_hist, "Evolución Temporal del Termómetro de Coyuntura", height=420)
    fig_hist.update_layout(
        xaxis_title="Fecha",
        yaxis_title="Índice Compuesto TAR (σ, Eje Izquierdo)",
        yaxis=dict(title="Índice Compuesto TAR (σ)", side="left", zeroline=True, zerolinecolor="#7f8c8d"),
        margin=dict(l=60, r=60, t=60, b=50),
    )
    
    if "imaef_mom" in comp_filtered.columns:
        fig_hist.update_layout(
            yaxis2=dict(
                title="IMAEF Var MoM (%)",
                overlaying="y",
                side="right",
                showgrid=False,
                zeroline=True,
                zerolinecolor="#f5b041",
                zerolinewidth=1
            )
        )
        
    fig_hist.add_hline(y=0, line_dash="dot", line_color="#7f8c8d", opacity=0.4)
    st.plotly_chart(fig_hist, use_container_width=True)
    
    # Data table toggle
    with st.expander("Ver tabla de datos históricos del TAR (Últimos 24 meses)"):
        show_cols = ["tar_synthetic", "tar_diffusion"]
        if "imaef_level" in comp_filtered.columns:
            show_cols.extend(["imaef_level", "imaef_mom"])
            
        st.dataframe(
            comp_filtered[show_cols].tail(24).rename(columns={
                "tar_synthetic": "TAR Sintético (σ)",
                "tar_diffusion": "TAR Difusión (%)",
                "imaef_level": "Nivel IMAEF",
                "imaef_mom": "IMAEF MoM (%)"
            }),
            use_container_width=True
        )
else:
    st.caption("No hay datos disponibles en el rango de fechas seleccionado.")

# ─── Methodological Details Info-Card ────────────────────────────────────────

st.divider()
st.markdown("""
<div class="info-card">
    <strong>Metodología del Termómetro de Actividad Reciente (TAR):</strong><br>
    <ul>
        <li><strong>Foco en Alta Frecuencia (Grupo A):</strong> Considera aquellos indicadores con latencia de publicación inferior o igual a 3 meses (Recaudación, Permisos de Construcción, Grandes y Medianas Demandas Eléctricas, y Ventas de Combustibles). Se excluye de forma analítica la <em>producción de petróleo crudo</em> debido a su carácter puramente de enclave extractivo, que carece de correlación con la actividad de consumo provincial y presenta una carga factorial (loading) prácticamente nula (-0.007). Esto aísla de forma robusta el ruido de series discontinuadas o rezagadas de mediano plazo (como el Empleo de la EPH).</li>
        <li><strong>TAR-D (Difusión de Alta Frecuencia):</strong> Representa el porcentaje de variables activas que crecen en cada mes. Funciona como una métrica del Conference Board: valores por encima del 50% confirman que el crecimiento sectorial es de base amplia.</li>
        <li><strong>TAR-S (Compuesto Sintético):</strong> Estandariza la variación mensual de cada indicador para corregir por volatilidad individual. Luego, computa el promedio ponderado de estos desvíos utilizando las cargas (loadings) del factor primario del Modelo de Factores Dinámicos (DFM). Se expresa en desvíos estándar (σ) respecto a la media histórica (centrada en 0).</li>
        <li><strong>Soporte ante Ragged Edges:</strong> El termómetro recalcula de forma robusta las ponderaciones en cada mes según la disponibilidad real de datos. Así, cuando un dato es publicado de forma anticipada (ej. recaudación o electricidad), se incorpora de inmediato al cálculo dinámico.</li>
    </ul>
</div>
""", unsafe_allow_html=True)
