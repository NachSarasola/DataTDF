"""Page 7: Estructura del DFM y Regímenes de Ciclo Histórico."""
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

from apps.dashboard import load_imaef, load_block_weights
from tdf_pipeline.reporting.charts import create_factor_contribution_chart
from tdf_pipeline.reporting.design_system import (
    COLORS,
    FACTOR_COLORS,
    base_layout,
)

st.title("Estructura DFM y Regímenes Históricos")
st.caption(
    "Descomposición estructural del Modelo de Factores Dinámicos (DFM) y clasificación de ciclos económicos provinciales."
)

# ─── Load Data ───────────────────────────────────────────────────────────────

imaef_df = load_imaef()
weights_df = load_block_weights()

if imaef_df is None or imaef_df.empty:
    st.warning("Sin datos del IMAEF. Ejecutá el pipeline completo.")
    st.stop()

tab_factors, tab_regimes = st.tabs([
    "🧩 Contribución de Factores y Pesos Sectoriales",
    "📜 Regímenes y Fases de Ciclo Histórico"
])

# ─── Tab 1: Contribución de Factores ─────────────────────────────────────────
with tab_factors:
    st.subheader("Contribución de Factores Latentes al IMAEF")
    st.markdown(
        "El DFM condensa el panel en tres factores de bloque estandarizados. A continuación "
        "se visualiza cómo aportó cada dimensión sectorial a la tendencia final del IMAEF."
    )
    
    # We can create a stacked contribution chart using the factors columns in imaef_df
    # The columns starting with factor_ are: factor_demanda_interna, factor_turismo, factor_industria_hidrocarburos
    factor_cols = [c for c in imaef_df.columns if c.startswith("factor_")]
    
    if factor_cols:
        fig_contrib = go.Figure()
        
        # Build stacked area plot
        for fc in factor_cols:
            color = FACTOR_COLORS.get(fc, COLORS["neutral"])
            name = fc.replace("factor_", "").replace("_", " ").title()
            
            fig_contrib.add_trace(go.Scatter(
                x=imaef_df.index,
                y=imaef_df[fc],
                name=name,
                stackgroup="one",
                mode="lines",
                line=dict(width=0.5, color=color),
                fillcolor=color,
                hovertemplate=f"%{{x|%b %Y}}<br>{name}: %{{y:+.3f}}<extra></extra>"
            ))
            
        fig_contrib = base_layout(fig_contrib, "Contribución Estandarizada Acumulada", height=420)
        fig_contrib.update_layout(
            xaxis_title="Fecha",
            yaxis_title="Contribución Estandarizada",
            margin=dict(l=60, r=40, t=60, b=50)
        )
        
        st.plotly_chart(fig_contrib, use_container_width=True)
    else:
        st.info("No se encontraron columnas de factores en el dataset actual.")
        
    # Ridge block weights
    if weights_df is not None and not weights_df.empty:
        st.divider()
        st.subheader("Ponderadores de Bloque Estimados (Ridge)")
        st.markdown(
            "Estos coeficientes determinan la importancia relativa de cada factor en la constitución final "
            "del indicador de actividad provincial."
        )
        
        show_weights = weights_df.copy()
        if "block" in show_weights.columns:
            show_weights["block"] = show_weights["block"].str.replace("_", " ").str.title()
            show_weights = show_weights.rename(columns={
                "block": "Bloque / Dimensión",
                "ridge_weight": "Peso Ridge (Modelo)",
                "empirical_weight": "Peso Empírico (Observado)",
                "pgb_sectoral_weight": "Peso Estructural (Cuentas Nacionales)"
            })
            st.dataframe(show_weights, use_container_width=True)
            
# ─── Tab 2: Regímenes y Ciclos Económicos ────────────────────────────────────
with tab_regimes:
    st.subheader("Clasificación de Períodos por Regímenes Cuantiles")
    st.markdown(
        "A partir de los percentiles históricos del factor principal del IMAEF, se clasifica a la economía "
        "de Tierra del Fuego en cuatro regímenes de dinamismo."
    )
    
    # Critical explanatory note
    st.markdown("""
    <div style="background-color: #fcf3cf; border-left: 5px solid #f1c40f; border-radius: 8px; padding: 16px 20px; margin-bottom: 24px;">
        <strong style="color: #7f8c8d;">⚠️ Nota de Clasificación Cíclica:</strong><br>
        <p style="font-size: 0.85rem; color: #7f8c8d; line-height: 1.4; margin: 6px 0 0 0;">
            Esta clasificación agrupa los períodos basándose exclusivamente en percentiles históricos del factor principal 
            del IMAEF (los peores 25% de meses se etiquetan como recesión). Se trata de una <strong>clasificación descriptiva</strong> 
            y retrospectiva, no de un modelo predictivo de cambios de régimen de Markov. Debe ser utilizado para análisis de ciclo histórico.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Calculate regimes based on percentiles of imaef_factor (or imaef_level growth)
    reg_df = imaef_df.copy()
    reg_df.index = pd.to_datetime(reg_df.index)
    
    # Compute percentiles
    p25 = reg_df["imaef_factor"].quantile(0.25)
    p50 = reg_df["imaef_factor"].quantile(0.50)
    p75 = reg_df["imaef_factor"].quantile(0.75)
    
    def classify_regime(val):
        if val <= p25:
            return "🔴 Recesión / Contracción Severa"
        elif val <= p50:
            return "🟡 Desaceleración / Meseta Baja"
        elif val <= p75:
            return "🟢 Crecimiento Moderado / Estable"
        else:
            return "🔥 Expansión / Pico Cíclico"
            
    reg_df["Régimen"] = reg_df["imaef_factor"].apply(classify_regime)
    
    # Render historical chart of regimes
    fig_reg = go.Figure()
    
    # We can plot the imaef_factor and color it by regime
    # For a nice time-series representation, let's plot the line colored or segmented
    colors_map = {
        "🔴 Recesión / Contracción Severa": "#e74c3c",
        "🟡 Desaceleración / Meseta Baja": "#f39c12",
        "🟢 Crecimiento Moderado / Estable": "#3498db",
        "🔥 Expansión / Pico Cíclico": "#27ae60"
    }
    
    fig_reg.add_trace(go.Scatter(
        x=reg_df.index,
        y=reg_df["imaef_factor"],
        name="Factor DFM IMAEF",
        line=dict(color="#2c3e50", width=2.5),
        hovertemplate="%{x|%b %Y}<br>Factor: %{y:+.3f}<br>Régimen: %{customdata}<extra></extra>",
        customdata=reg_df["Régimen"]
    ))
    
    # Highlight bands
    fig_reg.add_hrect(y0=reg_df["imaef_factor"].min(), y1=p25, fillcolor="rgba(231,76,60,0.06)", line_width=0, annotation_text="Contracción (P25)", annotation_position="bottom left")
    fig_reg.add_hrect(y0=p25, y1=p50, fillcolor="rgba(243,156,18,0.06)", line_width=0, annotation_text="Meseta Baja (P50)", annotation_position="left")
    fig_reg.add_hrect(y0=p50, y1=p75, fillcolor="rgba(52,152,219,0.06)", line_width=0, annotation_text="Estable (P75)", annotation_position="left")
    fig_reg.add_hrect(y0=p75, y1=reg_df["imaef_factor"].max(), fillcolor="rgba(39,174,96,0.06)", line_width=0, annotation_text="Expansión", annotation_position="top left")
    
    fig_reg = base_layout(fig_reg, "Cronología Histórica del Ciclo Fueguino", height=420)
    fig_reg.update_layout(
        xaxis_title="Fecha",
        yaxis_title="Factor DFM Agregado (σ)",
        margin=dict(l=60, r=40, t=60, b=50)
    )
    
    st.plotly_chart(fig_reg, use_container_width=True)
    
    # Pie chart/Distribution of Regimes
    st.divider()
    col_p1, col_p2 = st.columns([1, 1.2])
    
    with col_p1:
        st.markdown("##### Frecuencia Histórica de Regímenes")
        counts = reg_df["Régimen"].value_counts().reset_index()
        counts.columns = ["Régimen", "Meses"]
        
        fig_pie = go.Figure(go.Pie(
            labels=counts["Régimen"],
            values=counts["Meses"],
            hole=0.4,
            marker_colors=[colors_map[r] for r in counts["Régimen"]],
            hovertemplate="%{label}<br>%{value} meses (%{percent})<extra></extra>"
        ))
        fig_pie.update_layout(
            margin=dict(l=20, r=20, t=20, b=20),
            height=280,
            font=dict(family="Inter, system-ui, sans-serif"),
            showlegend=False
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col_p2:
        st.markdown("##### Cronología Reciente (Últimos 18 meses)")
        display_reg = reg_df[["Régimen", "imaef_level", "imaef_factor"]].tail(18).copy()
        
        display_reg = display_reg.rename(columns={
            "imaef_level": "Nivel IMAEF",
            "imaef_factor": "Factor DFM (σ)"
        })
        # Format index to show Spanish dates
        display_reg.index = display_reg.index.strftime("%B %Y").str.title()
        
        st.dataframe(
            display_reg.style.format({
                "Nivel IMAEF": "{:.1f}",
                "Factor DFM (σ)": "{:+.3f}"
            }),
            use_container_width=True,
            height=280
        )
