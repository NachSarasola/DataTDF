"""Page 3: Proyección VAB Trimestral (Nowcast)."""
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

from apps.dashboard import load_imaef, load_nowcast, load_news, load_modeling_transforms
from tdf_pipeline.reporting.charts import create_nowcast_chart, create_waterfall_chart
from tdf_pipeline.reporting.advanced_charts import (
    create_fan_chart, create_gauge_chart, create_divergence_chart,
    add_macro_annotations,
)
from tdf_pipeline.reporting.design_system import (
    render_chart_tooltip,
    lazy_chart_container,
    get_uid_to_name_mapping,
    format_uid,
)

st.title("Proyección VAB Trimestral (Nowcast)")
st.caption("Proyección del Valor Agregado Bruto de Tierra del Fuego mediante Filtro de Kalman y descomposición de novedades.")

# ─── Premium Economic Warning & Actionability Disclaimer ─────────────────────
st.warning(
    "⚠️ **Límites de la Proyección (Nowcast) de PGB/VAB:** "
    "La estimación trimestral del Producto Geográfico Bruto (VAB) a nivel provincial en Argentina está sujeta a una altísima volatilidad macroeconómica, shocks estructurales y demoras de hasta años en la publicación de datos base de cuentas nacionales. "
    "Por lo tanto, la proyección mostrada debe interpretarse con cautela como una **tendencia teórica de mediano plazo**.\n\n"
    "Para la toma de decisiones coyunturales inmediatas y precisas, se recomienda priorizar el **Termómetro de Actividad Reciente (TAR)** y el **Índice de Difusión**, los cuales se calculan directamente sobre datos mensuales observados sin supuestos econométricos paramétricos."
)

nowcast = load_nowcast()
imaef = load_imaef()
news = load_news()
transforms = load_modeling_transforms()

if nowcast is None or nowcast.empty:
    st.warning("Sin datos de nowcast. Ejecutá `python scripts/run_models.py`")
    st.stop()

uid_to_name = get_uid_to_name_mapping(transforms)

tab_projection, tab_news = st.tabs([
    "📈 Proyección y Bandas de Confianza (VAB Nowcast)",
    "⚡ Novedades y Revisiones de Datos (News Decomposition)"
])

# ─── Tab 1: Proyección VAB Nowcast ───────────────────────────────────────────
with tab_projection:
    st.subheader(f"Fan Chart — Intervalos de Confianza")
    st.markdown(
        "Las bandas sombreadas representan el intervalo de confianza (incertidumbre) del Filtro de Kalman. "
        "A mayor horizonte de proyección o menor densidad de datos en el trimestre, las bandas se ensanchan."
    )
    
    n_periods = st.slider("Períodos históricos a visualizar", min_value=8, max_value=40, value=16, key="fan_periods")
    
    fig_fan = create_fan_chart(nowcast, n_periods=n_periods)
    if st.session_state.filters.get("show_annotations", False):
        fig_fan = add_macro_annotations(fig_fan)
    st.plotly_chart(fig_fan, use_container_width=True)
    
    # Standard Bar Chart
    with lazy_chart_container("Nowcast vs Observado (clic para ver)"):
        st.subheader("Nowcast vs Observado")
        fig_bar = create_nowcast_chart(nowcast, n_periods=n_periods)
        st.plotly_chart(fig_bar, use_container_width=True)
        
    # Gauge Chart
    with lazy_chart_container("Señal de Actividad (clic para ver)"):
        st.subheader("Señal de Actividad")
        if "nowcast" in nowcast.columns:
            nowcast_values = nowcast["nowcast"].dropna()
            if len(nowcast_values) > 5:
                current = nowcast_values.iloc[-1]
                fig_gauge = create_gauge_chart(current, nowcast_values, "Nowcast VAB")
                st.plotly_chart(fig_gauge, use_container_width=True)
                
    # Divergence Chart
    with lazy_chart_container("Brecha Nowcast vs Observado (clic para ver)"):
        st.subheader("Brecha Nowcast vs Observado")
        if "nowcast" in nowcast.columns and "pgb_growth_actual" in nowcast.columns:
            df_div = nowcast.dropna(subset=["nowcast", "pgb_growth_actual"]).copy()
            if len(df_div) > 2:
                df_div["date"] = pd.PeriodIndex(df_div["target_quarter"], freq="Q").to_timestamp()
                df_div = df_div.set_index("date")
                fig_div = create_divergence_chart(df_div["nowcast"], df_div["pgb_growth_actual"])
                st.plotly_chart(fig_div, use_container_width=True)
                
    # Data Table
    with st.expander("Ver tabla de datos detallada (Proyección Nowcast)"):
        display_nc = nowcast.tail(n_periods).copy()
        
        # Scale fraction values to percentage (%)
        cols_to_scale = ["imaef_quarterly", "nowcast", "ci_low", "ci_high"]
        for col in cols_to_scale:
            if col in display_nc.columns:
                display_nc[col] = display_nc[col] * 100
                
        # Rename columns to human-readable Spanish names
        rename_cols = {
            "target_quarter": "Trimestre",
            "months_observed": "Meses Observados",
            "imaef_quarterly": "Variación IMAEF Trimestral (%)",
            "nowcast": "Proyección VAB / Nowcast (%)",
            "ci_low": "Límite Inferior (IC 95%) (%)",
            "ci_high": "Límite Superior (IC 95%) (%)",
        }
        
        existing_cols = [c for c in ["target_quarter", "months_observed", "imaef_quarterly", "nowcast", "ci_low", "ci_high"] if c in display_nc.columns]
        display_nc = display_nc[existing_cols].rename(columns=rename_cols)
        
        st.dataframe(
            display_nc.style.format({
                "Variación IMAEF Trimestral (%)": "{:+.2f}%",
                "Proyección VAB / Nowcast (%)": "{:+.2f}%",
                "Límite Inferior (IC 95%) (%)": "{:+.2f}%",
                "Límite Superior (IC 95%) (%)": "{:+.2f}%",
            }),
            use_container_width=True
        )

# ─── Tab 2: Novedades y Revisiones de Datos ──────────────────────────────────
with tab_news:
    st.subheader("Descomposición de Revisiones (Bańbura-Modugno)")
    st.markdown(
        "Cuando un indicador económico publica un dato real que difiere del valor esperado por el modelo, "
        "se genera una **sorpresa o noticia de datos (news)**. Esta sección desglosa qué variables específicas "
        "provocaron que la estimación del VAB para el trimestre bajo análisis se revise hacia arriba (+) o hacia abajo (-)."
    )
    
    if news is None or news.empty:
        st.info("Sin datos detallados de descomposición de revisiones.")
    else:
        news_mapped = news.copy()
        if "indicator" in news_mapped.columns:
            news_mapped["indicator"] = news_mapped["indicator"].apply(lambda x: format_uid(x, uid_to_name))
            
        col_news1, col_news2, col_news3 = st.columns(3)
        with col_news1:
            top_n = st.slider("Principales aportantes a mostrar", min_value=5, max_value=20, value=10)
        with col_news2:
            if "target_quarter" in news_mapped.columns:
                target_q = st.selectbox("Trimestre a analizar", options=sorted(news_mapped["target_quarter"].unique()), index=len(news_mapped["target_quarter"].unique()) - 1)
            else:
                target_q = None
        with col_news3:
            chart_type = st.selectbox("Visualización", options=["Cascada (Waterfall)", "Barras de Aporte"])
            
        filtered_news = news_mapped[news_mapped["target_quarter"] == target_q] if target_q and "target_quarter" in news_mapped.columns else news_mapped
        
        if chart_type == "Cascada (Waterfall)":
            fig_news = create_waterfall_chart(filtered_news, top_n=top_n, title=f"Descomposición de Revisiones — {target_q}" if target_q else "Descomposición")
            st.plotly_chart(fig_news, use_container_width=True)
        else:
            top_news = filtered_news.reindex(filtered_news["contribution"].abs().sort_values(ascending=False).index).head(top_n)
            fig_news_bar = go.Figure(go.Bar(
                x=top_news["indicator"].str[:35],
                y=top_news["contribution"] * 100,
                marker_color=["#27ae60" if v >= 0 else "#e74c3c" for v in top_news["contribution"]],
                hovertemplate="%{x}<br>Contribución: %{y:+.4f} pp<extra></extra>",
            ))
            fig_news_bar.update_layout(
                title=f"Contribuciones al Nowcast — {target_q}" if target_q else "Contribuciones",
                template="plotly_white", height=400,
                font=dict(family="Inter, system-ui, sans-serif"),
                margin=dict(l=60, r=30, t=60, b=100),
            )
            fig_news_bar.update_xaxes(tickangle=-45)
            fig_news_bar.update_yaxes(title="Puntos Porcentuales (pp)")
            st.plotly_chart(fig_news_bar, use_container_width=True)
            
        # Summary metrics
        delta_nc = filtered_news["delta_nowcast"].iloc[0] * 100 if "delta_nowcast" in filtered_news.columns else filtered_news["contribution"].sum() * 100
        st.markdown(f'<div class="info-card"><strong>Efecto Neto Acumulado de la Revisión:</strong> {delta_nc:+.3f} pp (puntos porcentuales de variación trimestral)</div>', unsafe_allow_html=True)
        
        c_news1, c_news2, c_news3 = st.columns(3)
        with c_news1:
            positive = filtered_news[filtered_news["contribution"] > 0]
            st.metric("Sorpresas Expansivas (+)", len(positive), f"{positive['contribution'].sum()*100:+.3f} pp")
        with c_news2:
            negative = filtered_news[filtered_news["contribution"] < 0]
            st.metric("Sorpresas Recesivas (-)", len(negative), f"{negative['contribution'].sum()*100:+.3f} pp")
        with c_news3:
            if not filtered_news.empty:
                top_contributor = filtered_news.loc[filtered_news["contribution"].abs().idxmax()]
                st.metric("Mayor Impactante", str(top_contributor["indicator"])[:20], f"{top_contributor['contribution']*100:+.3f} pp")
                
        # Detail Table
        st.markdown("#### Detalle de Publicaciones Económicas Recientes y Sorpresas")
        cols_show = [c for c in ["indicator", "month", "actual", "expected", "news", "contribution"] if c in filtered_news.columns]
        if not filtered_news.empty:
            display_news_tbl = filtered_news[cols_show].sort_values("contribution", key=lambda x: x.abs(), ascending=False).head(20).copy()
            
            rename_cols_news = {
                "indicator": "Indicador / Variable",
                "month": "Período del Dato",
                "actual": "Dato Publicado (Saneado)",
                "expected": "Dato Esperado (Modelo)",
                "news": "Sorpresa (Noticia)",
                "contribution": "Aporte al Nowcast",
            }
            display_news_tbl = display_news_tbl.rename(columns=rename_cols_news)
            st.dataframe(display_news_tbl, use_container_width=True)
