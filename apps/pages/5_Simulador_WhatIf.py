"""Page 5: Simulador What-If de Shocks Económicos."""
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
    get_uid_to_name_mapping,
    format_uid,
    COLORS,
    base_layout,
)

st.title("Simulador What-If de Shocks (Coyuntura 2.0)")
st.caption(
    "Evaluá escenarios alternativos: simulación de shocks mensuales MoM sobre los indicadores clave "
    "y estimación de su propagación hacia los factores del DFM y el nivel final del IMAEF."
)

# ─── Load Data ───────────────────────────────────────────────────────────────

indicators = load_indicators()
transforms = load_modeling_transforms()
imaef = load_imaef()

if indicators is None or indicators.empty or transforms is None or transforms.empty or imaef is None or imaef.empty:
    st.warning("Sin datos de indicadores, transformaciones o IMAEF. Ejecutá el pipeline completo.")
    st.stop()

# Spanish labels mapping
uid_to_name = get_uid_to_name_mapping(transforms)

# ─── Sidebar Controls (Perfectionist Improvements) ──────────────────────────
st.sidebar.markdown("### 🛠️ Ajustes de Alta Precisión")

ref_era = st.sidebar.selectbox(
    "Período de Referencia",
    ["Era Moderna (2015-2026) [Recomendado]", "Histórico Completo (2004-2026)"],
    index=0,
    help="Define el rango histórico para calcular la media y desvío estándar de los indicadores con los que se normalizan los shocks."
)

opt_permits = st.sidebar.toggle(
    "Alinear Rezago de Permisos (t-2)",
    value=True,
    help="Desplaza los permisos de edificación 2 meses hacia atrás para sincronizar el trámite administrativo con el inicio de obra física real en la simulación."
)

opt_energy = st.sidebar.toggle(
    "Filtrar Ruido Térmico en Energía",
    value=True,
    help="Aplica un ajuste estacional mensual a la demanda de electricidad para eliminar los picos extremos de calefacción invernal en la simulación."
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

if "Era Moderna" in ref_era:
    indicators_work = indicators_work[indicators_work.index >= "2015-01-01"]

# Re-assign to indicators so all downstream calculations and standardizations use the optimized data
indicators = indicators_work

# ─── Selection of variables for shock ────────────────────────────────────────

KEY_SHOCK_VARS = [
    ("recaudacion_total", "demanda_interna", 0.061),
    ("combustibles_ventas", "demanda_interna", 0.150),
    ("elec_grandes_demandas", "industria_hidrocarburos", 0.037),
    ("construccion_permisos", "demanda_interna", 0.103),
    ("pernoctaciones_ushuaia", "turismo", 0.394),
    ("ind_personal_electronica", "industria_hidrocarburos", 0.206),
]

st.info(
    "⚡ **¿Cómo funciona el simulador?** Ingresá shocks porcentuales mensuales (MoM) sobre los indicadores de alta frecuencia "
    "en la barra izquierda. El modelo estandariza estas variaciones según su volatilidad histórica, "
    "las propaga a los tres factores latentes (Demanda, Turismo e Industria) a través de sus cargas (loadings) del Filtro de Kalman "
    "y recalcula el impacto resultante en el nivel agregado del **IMAEF**."
)

col_ctrl, col_viz = st.columns([1, 1.5])

# Standard deviations and means for standardization
stds = indicators.std()
means = indicators.mean()

shocks = {}
with col_ctrl:
    st.markdown("##### Configurar Shocks (Variación MoM %)")
    
    for var, factor, loading in KEY_SHOCK_VARS:
        if var in indicators.columns:
            # Show current last MoM change as reference
            s = indicators[var].dropna()
            last_mom_val = s.iloc[-1] * 100 if len(s) > 0 else 0.0
            
            shocks[var] = st.slider(
                format_uid(var, uid_to_name),
                min_value=-50.0,
                max_value=50.0,
                value=0.0,
                step=5.0,
                key=f"shock_{var}",
                help=f"Último dato real MoM: {last_mom_val:+.1f}%. Factor: {factor.replace('_', ' ').title()}"
            )

# Calculate dynamic propagation of shocks
impact_factors = {"demanda_interna": 0.0, "turismo": 0.0, "industria_hidrocarburos": 0.0}

for var, factor, loading in KEY_SHOCK_VARS:
    if var in indicators.columns and shocks[var] != 0.0:
        # Convert percent to decimal variation
        shock_val = shocks[var] / 100.0
        
        # Standardize the shock
        # (shock - historical mean of variations) / standard deviation
        z_shock = (shock_val - means[var]) / stds[var] if stds[var] > 0 else 0.0
        
        # Propagate to factor
        impact_factors[factor] += z_shock * loading

# Block weights to calculate IMAEF change
# Weights from data/analytics/imaef_block_weights.csv:
# Demanda Interna: 0.3932, Turismo: 0.08, Industria: 0.5268
block_weights = {
    "demanda_interna": 0.3932,
    "turismo": 0.08,
    "industria_hidrocarburos": 0.5268
}

total_imaef_impact_z = sum(impact_factors[f] * block_weights[f] for f in impact_factors)
# Convert impact in Z-score of IMAEF to points index change
# Standard deviation of monthly variation in IMAEF level is approx 1.8 points
imaef_std = float(imaef["imaef_level"].diff().std())
imaef_impact_points = total_imaef_impact_z * imaef_std

# ─── Visualization ───────────────────────────────────────────────────────────

with col_viz:
    st.markdown("##### Impacto Proyectado sobre IMAEF")
    
    # Render KPI Cards of impacts
    c_i1, c_i2 = st.columns(2)
    
    impact_color = COLORS["positive"] if imaef_impact_points >= 0 else COLORS["negative"]
    c_i1.markdown(f"""
    <div class="kpi-card" style="border-left: 5px solid {impact_color}; height: 120px; display:flex; flex-direction:column; justify-content:center;">
        <div class="kpi-label">Impacto Neto en Nivel IMAEF</div>
        <div class="kpi-value" style="color: {impact_color};">{imaef_impact_points:+.2f} pts</div>
        <div class="kpi-delta" style="color:#7f8c8d;">Variación absoluta estimada</div>
    </div>
    """, unsafe_allow_html=True)
    
    pct_impact = (imaef_impact_points / float(imaef["imaef_level"].iloc[-1])) * 100
    c_i2.markdown(f"""
    <div class="kpi-card" style="border-left: 5px solid {impact_color}; height: 120px; display:flex; flex-direction:column; justify-content:center;">
        <div class="kpi-label">Variación Proyectada (%)</div>
        <div class="kpi-value" style="color: {impact_color};">{pct_impact:+.2f}%</div>
        <div class="kpi-delta" style="color:#7f8c8d;">Variación porcentual sobre el último mes</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Dynamic Factors Breakdown
    st.markdown("###### Impacto por Factor Latente")
    cf1, cf2, cf3 = st.columns(3)
    
    def render_factor_kpi(label, val):
        col = COLORS["positive"] if val >= 0 else COLORS["negative"]
        return f"""
        <div style="background:#fdfefe; border:1px solid #e5e8e8; border-radius:8px; padding:12px; text-align:center;">
            <div style="font-size:0.75rem; text-transform:uppercase; color:#7f8c8d;">{label}</div>
            <div style="font-size:1.2rem; font-weight:700; color:{col}; margin-top:4px;">{val:+.3f} σ</div>
        </div>"""
        
    cf1.markdown(render_factor_kpi("Demanda", impact_factors["demanda_interna"]), unsafe_allow_html=True)
    cf2.markdown(render_factor_kpi("Turismo", impact_factors["turismo"]), unsafe_allow_html=True)
    cf3.markdown(render_factor_kpi("Industria", impact_factors["industria_hidrocarburos"]), unsafe_allow_html=True)

# ─── Compare IMAEF series ───────────────────────────────────────────────────

st.divider()
st.subheader("Simulación de la Trayectoria del IMAEF")
st.markdown(
    "Visualizá la serie histórica del IMAEF comparando el escenario base observado contra el "
    "escenario simulado tras aplicar los shocks configurados."
)

start_year = st.slider("Filtro de fecha para visualización (Año inicial)", min_value=2015, max_value=2026, value=2021)
start_date_filter = pd.Timestamp(f"{start_year}-01-01")

# Build simulated series
sim_imaef = imaef.copy()
sim_imaef.index = pd.to_datetime(sim_imaef.index)

# Create columns for observed vs simulated
sim_imaef["imaef_simulated"] = sim_imaef["imaef_level"].copy()
# Apply shock only to the most recent month
sim_imaef.loc[sim_imaef.index[-1], "imaef_simulated"] = float(sim_imaef["imaef_level"].iloc[-1]) + imaef_impact_points

# Filter
sim_filtered = sim_imaef[sim_imaef.index >= start_date_filter]

if not sim_filtered.empty:
    fig_sim = go.Figure()
    
    # Scenario base
    fig_sim.add_trace(go.Scatter(
        x=sim_filtered.index,
        y=sim_filtered["imaef_level"],
        name="Escenario Base (Observado)",
        line=dict(color="#95a5a6", width=2, dash="dot"),
        hovertemplate="%{x|%b %Y}<br>Observado: %{y:.1f}<extra></extra>"
    ))
    
    # Scenario simulated
    fig_sim.add_trace(go.Scatter(
        x=sim_filtered.index,
        y=sim_filtered["imaef_simulated"],
        name="Escenario Simulado (Shock)",
        line=dict(color="#2c5f8a", width=3.5),
        hovertemplate="%{x|%b %Y}<br>Simulado: %{y:.1f}<extra></extra>"
    ))
    
    fig_sim = base_layout(fig_sim, "Nivel IMAEF: Escenario Base vs. Simulado", height=420)
    fig_sim.update_layout(
        xaxis_title="Fecha",
        yaxis_title="Índice IMAEF",
        margin=dict(l=60, r=40, t=60, b=50),
    )
    
    st.plotly_chart(fig_sim, use_container_width=True)
else:
    st.caption("Sin datos para graficar en el rango de fechas seleccionado.")
