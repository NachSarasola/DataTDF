"""Page 8: Explorador de Indicadores del Panel PEP."""
from __future__ import annotations

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy import stats as scipy_stats

from apps.dashboard import load_indicators, load_modeling_transforms, load_imaef
from tdf_pipeline.reporting.design_system import (
    get_uid_to_name_mapping,
    format_uid,
    COLORS,
    base_layout,
)

st.title("Explorador de Indicadores")
st.caption(
    "Visualización y diagnóstico estadístico individual de los indicadores mensuales que integran el panel."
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

# Dropdown Selector
st.markdown("##### Seleccionar Variable del Panel")
sel_col = st.selectbox(
    "Variable",
    options=sorted([c for c in indicators.columns if c in uid_to_name or c in transforms["label"].values]),
    format_func=lambda x: format_uid(x, uid_to_name)
)

# Find metadata of this variable
meta = transforms[transforms["label"] == sel_col]
block_name = "Sin especificar"
tcode = 0

if not meta.empty:
    block_name = str(meta.iloc[0]["block"]).replace("_", " ").title()
    tcode = int(meta.iloc[0]["transform_code"])
    
st.markdown(f"**Bloque Sectorial:** `{block_name}` · **Código de Transformación:** `{tcode}`")

# ─── Filtering and Prep ──────────────────────────────────────────────────────

s_data = indicators[sel_col].dropna()

if s_data.empty:
    st.warning("La serie seleccionada está vacía.")
    st.stop()

tab_time, tab_dispersion, tab_dist = st.tabs([
    "📈 Serie Temporal (Transformada)",
    "🎯 Dispersión y Ajuste vs. IMAEF",
    "📊 Distribución de Frecuencias"
])

# ─── Tab 1: Serie Temporal ───────────────────────────────────────────────────
with tab_time:
    fig_time = go.Figure()
    fig_time.add_trace(go.Scatter(
        x=s_data.index,
        y=s_data,
        name=format_uid(sel_col, uid_to_name),
        line=dict(color="#2c5f8a", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(44, 95, 138, 0.08)",
        hovertemplate="%{x|%b %Y}<br>Valor: %{y:+.4f}<extra></extra>"
    ))
    
    fig_time = base_layout(fig_time, f"Evolución Histórica — {format_uid(sel_col, uid_to_name)}", height=400)
    fig_time.update_layout(
        xaxis_title="Fecha",
        yaxis_title="Variación Transformada (MoM Z-score o %)",
        margin=dict(l=60, r=40, t=60, b=50)
    )
    
    st.plotly_chart(fig_time, use_container_width=True)
    
    # KPI cards
    c_m1, c_m2, c_m3 = st.columns(3)
    c_m1.metric("Media de variaciones MoM", f"{s_data.mean():+.4f}")
    c_m2.metric("Volatilidad (Desvío Estándar)", f"{s_data.std():.4f}")
    c_m3.metric("Último mes cargado", s_data.index.max().strftime("%b %Y").upper())

# ─── Tab 2: Dispersión vs IMAEF ──────────────────────────────────────────────
with tab_dispersion:
    if imaef is not None and not imaef.empty:
        # Align series with IMAEF
        imaef_clean = imaef.copy()
        imaef_clean.index = pd.to_datetime(imaef_clean.index)
        
        # Calculate MoM variation of IMAEF as target
        imaef_clean["imaef_mom"] = imaef_clean["imaef_level"].pct_change()
        
        aligned_df = pd.DataFrame({"Indicator": s_data, "IMAEF_MoM": imaef_clean["imaef_mom"]}).dropna()
        
        if len(aligned_df) > 10:
            fig_disp = go.Figure()
            fig_disp.add_trace(go.Scatter(
                x=aligned_df["Indicator"],
                y=aligned_df["IMAEF_MoM"] * 100,
                mode="markers",
                marker=dict(color="#1b9e77", size=7, opacity=0.7),
                hovertemplate="Indicador: %{x:+.3f}<br>IMAEF MoM: %{y:+.2f}%<extra></extra>"
            ))
            
            # Trend line
            slope, intercept = np.polyfit(aligned_df["Indicator"], aligned_df["IMAEF_MoM"] * 100, 1)
            x_trend = np.linspace(aligned_df["Indicator"].min(), aligned_df["Indicator"].max(), 100)
            y_trend = slope * x_trend + intercept
            
            fig_disp.add_trace(go.Scatter(
                x=x_trend,
                y=y_trend,
                mode="lines",
                line=dict(color="#e74c3c", width=2),
                name="Tendencia lineal",
                hoverinfo="skip"
            ))
            
            fig_disp = base_layout(fig_disp, f"Dispersión: {format_uid(sel_col, uid_to_name)} vs. Var MoM IMAEF", height=380)
            fig_disp.update_layout(
                xaxis_title=f"Indicador Transformado",
                yaxis_title="Variación MoM IMAEF (%)",
                showlegend=False,
                margin=dict(l=60, r=40, t=60, b=50)
            )
            
            st.plotly_chart(fig_disp, use_container_width=True)
            
            # Calculate R2
            r_val, p_val = scipy_stats.pearsonr(aligned_df["Indicator"], aligned_df["IMAEF_MoM"])
            r2 = r_val ** 2
            
            st.markdown(f"""
            <div class="info-card">
                <strong>Análisis de Ajuste Lineal:</strong><br>
                <ul>
                    <li><strong>Coeficiente de Determinación (R²):</strong> {r2*100:.2f}% de la varianza mensual del IMAEF es explicada linealmente por este indicador.</li>
                    <li><strong>Correlación de Pearson (r):</strong> {r_val:+.3f} (p-value: {p_val:.4f}).</li>
                    <li><strong>Grado de Tracción:</strong> {"🔥 Muy Alto" if r2 > 0.3 else "🟢 Alto" if r2 > 0.15 else "🟡 Moderado" if r2 > 0.05 else "⚪ Bajo/Estructural"}.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No hay suficientes datos alineados concurrentemente con el IMAEF.")
    else:
        st.info("Sin datos del IMAEF disponibles para cruzar.")

# ─── Tab 3: Distribución Histórica ───────────────────────────────────────────
with tab_dist:
    values = s_data.values
    if len(values) >= 10:
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(
            x=values,
            nbinsx=30,
            histnorm="probability density",
            marker_color="rgba(44, 95, 138, 0.4)",
            marker_line_color=COLORS["primary"],
            marker_line_width=1,
            name="Distribución"
        ))
        
        # Overlay KDE
        kde = scipy_stats.gaussian_kde(values)
        x_range = np.linspace(values.min(), values.max(), 200)
        y_kde = kde(x_range)
        
        fig_dist.add_trace(go.Scatter(
            x=x_range,
            y=y_kde,
            mode="lines",
            line=dict(color=COLORS["primary"], width=2.5),
            name="KDE"
        ))
        
        # Highlight last value
        last_val = values[-1]
        fig_dist.add_vline(
            x=last_val,
            line_dash="dash",
            line_color=COLORS["negative"],
            line_width=2,
            annotation_text=f"Último: {last_val:+.3f}"
        )
        
        fig_dist = base_layout(fig_dist, f"Distribución Histórica de Frecuencias — {format_uid(sel_col, uid_to_name)}", height=380)
        fig_dist.update_layout(
            xaxis_title="Valor Transformado",
            yaxis_title="Densidad de Probabilidad",
            showlegend=False,
            margin=dict(l=60, r=40, t=60, b=50)
        )
        
        st.plotly_chart(fig_dist, use_container_width=True)
    else:
        st.info("No hay suficientes datos para modelar la distribución de frecuencias.")
