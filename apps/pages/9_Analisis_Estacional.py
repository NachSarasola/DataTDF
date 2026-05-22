"""Page 9: Análisis de Estacionalidad de Tierra del Fuego (Valores Reales)."""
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

from apps.dashboard import load_real_levels, load_modeling_transforms
from tdf_pipeline.reporting.design_system import (
    get_uid_to_name_mapping,
    format_uid,
    COLORS,
    base_layout,
)

st.title("Estacionalidades y Ciclos Anuales")
st.caption(
    "Análisis cuantitativo de los patrones estacionales repetitivos en la economía provincial, "
    "calculado **exclusivamente sobre valores reales deflactados (físicos o constantes)**, libre de distorsiones inflacionarias."
)

real_levels = load_real_levels()
transforms = load_modeling_transforms()

if real_levels is None or real_levels.empty or transforms is None or transforms.empty:
    st.warning("Sin datos de niveles reales o transformaciones. Ejecutá el pipeline completo.")
    st.stop()

# Spanish labels mapping
uid_to_name = get_uid_to_name_mapping(transforms)

# ─── Sidebar Controls (Perfectionist Improvements) ──────────────────────────
st.sidebar.markdown("### 🛠️ Ajustes de Alta Precisión")

ref_era = st.sidebar.selectbox(
    "Período de Referencia",
    ["Era Moderna (2015-2026) [Recomendado]", "Histórico Completo (2004-2026)"],
    index=0,
    help="Define el rango histórico para el cálculo del índice estacional y la visualización de la matriz de calor."
)

opt_permits = st.sidebar.toggle(
    "Alinear Rezago de Permisos (t-2)",
    value=True,
    help="Desplaza los permisos de edificación 2 meses hacia atrás para sincronizar el trámite administrativo con el inicio de obra física real en la estacionalidad."
)

opt_energy = st.sidebar.toggle(
    "Filtrar Ruido Térmico en Energía",
    value=True,
    help="Aplica un ajuste estacional mensual a la demanda de electricidad para eliminar los picos extremos de calefacción invernal en la estacionalidad."
)

opt_show_inactive = st.sidebar.toggle(
    "Mostrar variables inactivas (Grupo C)",
    value=False,
    help="Habilita las variables discontinuadas o con más de 12 meses de rezago para el análisis."
)

# Calculate freshness lags to classify/filter
max_overall_date = real_levels.index.max()
var_lags = {}
for col in real_levels.columns:
    s = real_levels[col].dropna()
    if not s.empty:
        date_max = s.index.max()
        delta_months = (max_overall_date.year - date_max.year) * 12 + (max_overall_date.month - date_max.month)
        var_lags[col] = delta_months
    else:
        var_lags[col] = 999

# Apply optimizations to a working copy
real_levels_work = real_levels.copy()

if opt_permits and "construccion_permisos" in real_levels_work.columns:
    real_levels_work["construccion_permisos"] = real_levels_work["construccion_permisos"].shift(2)

if opt_energy:
    for col in ["elec_grandes_demandas", "elec_medianas_demandas"]:
        if col in real_levels_work.columns:
            monthly_means = real_levels_work.groupby(real_levels_work.index.month)[col].transform('mean')
            real_levels_work[col] = real_levels_work[col] - monthly_means

if "Era Moderna" in ref_era:
    real_levels_work = real_levels_work[real_levels_work.index >= "2015-01-01"]

# Re-assign to real_levels so all downstream calculations use the optimized data
real_levels = real_levels_work

# Month Names in Spanish
MONTHS_ES = [
    "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
    "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"
]

# Tabs layout
tab_month, tab_var = st.tabs([
    "📅 Explorador por Mes Calendario",
    "📊 Diagnóstico Estacional por Indicador"
])

# ─── TAB 1: EXPLORADOR POR MES CALENDARIO ────────────────────────────────────
with tab_month:
    st.markdown(
        "Seleccioná un mes del año para analizar qué variables de la economía provincial tienden a "
        "**expandirse o contraerse sistemáticamente** durante ese período, con su promedio histórico real y probabilidad."
    )
    
    sel_month_name = st.selectbox("Seleccionar Mes a Analizar", options=MONTHS_ES, index=4)  # Default: Mayo
    sel_month_num = MONTHS_ES.index(sel_month_name) + 1
    
    # Calculate statistics for each monthly variable in this month
    stats_list = []
    
    for col in real_levels.columns:
        if not opt_show_inactive and var_lags.get(col, 999) > 12:
            continue
        # Find if variable is quarterly or structural break
        meta = transforms[transforms["label"] == col]
        if not meta.empty:
            if meta.iloc[0].get("is_quarterly", False):
                continue  # Skip quarterly variables for high-frequency monthly calendar
            tcode = int(meta.iloc[0]["transform_code"])
            block = str(meta.iloc[0]["block"]).replace("_", " ").title()
        else:
            tcode = 2
            block = "Sin especificar"
            
        s_data = real_levels[col].dropna()
        if len(s_data) < 24:  # At least 2 years of data
            continue
            
        # Calculate monthly changes
        if tcode == 4:
            # Difference (for rates)
            mom = s_data.diff()
        else:
            # Percentage change (for levels/deflated values)
            mom = s_data.pct_change() * 100
            
        mom_month = mom[mom.index.month == sel_month_num].dropna()
        if mom_month.empty:
            continue
            
        mean_chg = mom_month.mean()
        count_obs = len(mom_month)
        
        if mean_chg > 0:
            prob = (mom_month > 0).mean() * 100
        else:
            prob = (mom_month < 0).mean() * 100
            
        stats_list.append({
            "col": col,
            "name": format_uid(col, uid_to_name),
            "block": block,
            "mean_change": mean_chg,
            "prob": prob,
            "obs": count_obs,
            "is_rate": (tcode == 4)
        })
        
    df_stats = pd.DataFrame(stats_list)
    
    if not df_stats.empty:
        # Split into expansion vs contraction
        df_up = df_stats[df_stats["mean_change"] > 0.05].sort_values("mean_change", ascending=False)
        df_down = df_stats[df_stats["mean_change"] < -0.05].sort_values("mean_change", ascending=True)
        
        st.markdown(f"#### Patrón Estacional de **{sel_month_name}**")
        
        c_up, c_down = st.columns(2)
        
        with c_up:
            st.markdown(
                f"<div style='background-color: rgba(46, 204, 113, 0.08); border-left: 5px solid #2ecc71; padding: 12px; border-radius: 4px; margin-bottom: 15px;'>"
                f"<strong style='color: #27ae60; font-size: 1.1em;'>🟢 Sectores que Históricamente AUMENTAN</strong><br>"
                f"<span style='font-size: 0.9em; color: #555;'>Indicadores con crecimiento promedio positivo en {sel_month_name} (valores reales).</span>"
                f"</div>",
                unsafe_allow_html=True
            )
            
            if not df_up.empty:
                for _, row in df_up.head(8).iterrows():
                    unit = "p.p." if row["is_rate"] else "%"
                    st.markdown(
                        f"<div class='info-card' style='padding: 8px 12px; margin-bottom: 6px; border-radius: 4px; border: 1px solid rgba(0,0,0,0.05);'>"
                        f"<div style='display: flex; justify-content: space-between; align-items: center;'>"
                        f"  <span style='font-weight: 500; font-size: 0.95em;'>{row['name']}</span>"
                        f"  <span style='color: #27ae60; font-weight: 600; font-size: 1em;'>+{row['mean_change']:.1f}{unit}</span>"
                        f"</div>"
                        f"<div style='display: flex; justify-content: space-between; font-size: 0.8em; color: #666; margin-top: 4px;'>"
                        f"  <span>📁 {row['block']}</span>"
                        f"  <span>Frecuencia de alzas: <b>{row['prob']:.0f}%</b> de los años</span>"
                        f"</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
            else:
                st.caption("No se detectaron indicadores con alzas significativas en este mes.")
                
        with c_down:
            st.markdown(
                f"<div style='background-color: rgba(231, 76, 60, 0.08); border-left: 5px solid #e74c3c; padding: 12px; border-radius: 4px; margin-bottom: 15px;'>"
                f"<strong style='color: #c0392b; font-size: 1.1em;'>🔴 Sectores que Históricamente DISMINUYEN</strong><br>"
                f"<span style='font-size: 0.9em; color: #555;'>Indicadores con contracción promedio en {sel_month_name} (valores reales).</span>"
                f"</div>",
                unsafe_allow_html=True
            )
            
            if not df_down.empty:
                for _, row in df_down.head(8).iterrows():
                    unit = "p.p." if row["is_rate"] else "%"
                    st.markdown(
                        f"<div class='info-card' style='padding: 8px 12px; margin-bottom: 6px; border-radius: 4px; border: 1px solid rgba(0,0,0,0.05);'>"
                        f"<div style='display: flex; justify-content: space-between; align-items: center;'>"
                        f"  <span style='font-weight: 500; font-size: 0.95em;'>{row['name']}</span>"
                        f"  <span style='color: #c0392b; font-weight: 600; font-size: 1em;'>{row['mean_change']:.1f}{unit}</span>"
                        f"</div>"
                        f"<div style='display: flex; justify-content: space-between; font-size: 0.8em; color: #666; margin-top: 4px;'>"
                        f"  <span>📁 {row['block']}</span>"
                        f"  <span>Frecuencia de caídas: <b>{row['prob']:.0f}%</b> de los años</span>"
                        f"</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
            else:
                st.caption("No se detectaron indicadores con caídas significativas en este mes.")
                
        # Interactive Summary Plotly Chart
        st.markdown("---")
        st.markdown(f"##### Resumen Visual: Cambios Promedio en **{sel_month_name}**")
        
        # Merge top 6 positive and top 6 negative for plotting
        df_plot = pd.concat([df_up.head(6), df_down.head(6)]).sort_values("mean_change", ascending=True)
        
        fig_month = go.Figure()
        colors_bar = ["#e74c3c" if x < 0 else "#2ecc71" for x in df_plot["mean_change"]]
        
        fig_month.add_trace(go.Bar(
            y=df_plot["name"],
            x=df_plot["mean_change"],
            orientation="h",
            marker_color=colors_bar,
            hovertemplate="Variable: %{y}<br>Cambio Promedio: %{x:+.1f}%<extra></extra>"
        ))
        
        fig_month = base_layout(fig_month, f"Cambio Promedio Histórico en {sel_month_name} (Sectores Seleccionados)", height=400)
        fig_month.update_layout(
            xaxis_title="Cambio Promedio (%) o Diferencia (p.p.)",
            yaxis_title="",
            margin=dict(l=220, r=40, t=50, b=50)
        )
        st.plotly_chart(fig_month, use_container_width=True)
        
    else:
        st.info("Sin estadísticas suficientes para computar el mes seleccionado.")


# ─── TAB 2: DIAGNÓSTICO ESTACIONAL POR INDICADOR ──────────────────────────────
with tab_var:
    st.markdown(
        "Seleccioná una variable para analizar en profundidad su perfil estacional base 100 promedio anual, "
        "sus tasas de crecimiento mes a mes y la **demostración real histórica** mediante una matriz térmica de datos reales."
    )
    
    # Dropdown Selector
    st.markdown("##### Seleccionar Variable del Panel")
    
    all_options = sorted([c for c in real_levels.columns if c in uid_to_name or c in transforms["label"].values])
    if not opt_show_inactive:
        options = [c for c in all_options if var_lags.get(c, 999) <= 12]
        if not options:
            options = all_options
    else:
        options = all_options
        
    sel_col = st.selectbox(
        "Variable",
        options=options,
        format_func=lambda x: format_uid(x, uid_to_name),
        key="seasonality_col"
    )
    
    # Prep Variable Data
    s_raw = real_levels[sel_col].dropna()
    meta = transforms[transforms["label"] == sel_col]
    
    if s_raw.empty:
        st.warning("La serie seleccionada está vacía.")
        st.stop()
        
    is_rate = False
    block_name = "Sin especificar"
    if not meta.empty:
        is_rate = (int(meta.iloc[0]["transform_code"]) == 4)
        block_name = str(meta.iloc[0]["block"]).replace("_", " ").title()
        
    # --- 1. Compute Base 100 Seasonal Index ---
    # For each year, divide each month by the year's average, then multiply by 100
    normalized_list = []
    for yr in s_raw.index.year.unique():
        yr_series = s_raw[s_raw.index.year == yr]
        if len(yr_series) >= 6:  # Need at least half a year to establish average
            avg_yr = yr_series.mean()
            if avg_yr != 0:
                normalized_list.append(yr_series / avg_yr * 100)
                
    if normalized_list:
        s_norm = pd.concat(normalized_list)
        # Average by calendar month (1 to 12)
        avg_index = [s_norm[s_norm.index.month == m].mean() for m in range(1, 13)]
    else:
        # Fallback if short history
        avg_index = [100.0] * 12
        
    # --- 2. Compute Average MoM Percent Change ---
    if is_rate:
        mom_series = s_raw.diff()
    else:
        mom_series = s_raw.pct_change() * 100
        
    avg_mom = [mom_series[mom_series.index.month == m].mean() for m in range(1, 13)]
    
    # Find Peaks and Troughs
    idx_max = np.argmax(avg_index)
    idx_min = np.argmin(avg_index)
    idx_grow = np.argmax(avg_mom)
    
    # ─── Metric Cards ────────────────────────────────────────────────────────
    c_m1, c_m2, c_m3 = st.columns(3)
    
    c_m1.metric(
        "🏆 Mes de Mayor Auge",
        MONTHS_ES[idx_max],
        f"+{avg_index[idx_max] - 100:.1f}% vs Promedio Anual",
        help="El mes calendario que registra históricamente el nivel de actividad más alto de todo el año."
    )
    
    c_m2.metric(
        "📉 Mes de Mayor Caída",
        MONTHS_ES[idx_min],
        f"{avg_index[idx_min] - 100:.1f}% vs Promedio Anual",
        delta_color="inverse",
        help="El mes calendario que registra históricamente el nivel de actividad más bajo de todo el año."
    )
    
    mom_unit = "p.p." if is_rate else "%"
    c_m3.metric(
        "🚀 Mayor Aumento Mensual",
        f"De {MONTHS_ES[idx_grow-1]} a {MONTHS_ES[idx_grow]}" if idx_grow > 0 else f"De Dic a Ene",
        f"+{avg_mom[idx_grow]:.1f} {mom_unit} prom.",
        help="El salto estacional intermensual más expansivo en promedio a lo largo de la historia."
    )
    
    # ─── 3. Plotly Seasonal Profile Chart ────────────────────────────────────
    st.markdown("---")
    st.markdown(f"##### Perfil Estacional Anual — {format_uid(sel_col, uid_to_name)}")
    
    fig_profile = go.Figure()
    
    # Line trace for Seasonal Index (Base 100)
    fig_profile.add_trace(go.Scatter(
        x=MONTHS_ES,
        y=avg_index,
        name="Índice Estacional (Base 100)",
        line=dict(color="#2c5f8a", width=3, shape="spline"),
        fill="tozeroy",
        fillcolor="rgba(44, 95, 138, 0.08)",
        hovertemplate="Mes: %{x}<br>Índice: %{y:.1f} (100 = Prom. Anual)<extra></extra>"
    ))
    
    # Bar trace for MoM Change (Secondary Axis)
    fig_profile.add_trace(go.Bar(
        x=MONTHS_ES,
        y=avg_mom,
        name="Variación Estacional MoM",
        yaxis="y2",
        marker_color="rgba(230, 126, 34, 0.4)",
        marker_line_color="#e67e22",
        marker_line_width=1,
        hovertemplate="Mes: %{x}<br>Var MoM: %{y:+.1f}%<extra></extra>"
    ))
    
    fig_profile = base_layout(fig_profile, "", height=400)
    fig_profile.update_layout(
        xaxis=dict(title="Mes Calendario"),
        yaxis=dict(
            title="Índice de Nivel Estacional (Promedio Anual = 100)",
            range=[min(avg_index) - 10, max(avg_index) + 10]
        ),
        yaxis2=dict(
            title="Variación Estacional Promedio MoM (%)",
            overlaying="y",
            side="right",
            showgrid=False
        ),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.7)"),
        margin=dict(l=60, r=60, t=30, b=50)
    )
    
    st.plotly_chart(fig_profile, use_container_width=True)
    
    # ─── 4. Heatmap: Demostración Real Histórica ──────────────────────────────
    st.markdown("---")
    st.markdown("##### 🧱 Demostración Real Histórica (Matriz por Año y Mes)")
    st.markdown(
        "Esta matriz térmica muestra la **evidencia empírica directa** a lo largo de los años. "
        "Permite comprobar visualmente que la estacionalidad es un fenómeno recurrente e innegable de la coyuntura provincial."
    )
    
    show_mode = st.radio(
        "Visualizar en la matriz:",
        options=["Valores Reales Deflactados (Nivel)", "Variación Estacional Mensual (MoM%)"],
        horizontal=True
    )
    
    # Prepare Pivot DataFrame
    # Rows = Year, Cols = Month
    df_pivot = s_raw.to_frame("value")
    df_pivot["year"] = df_pivot.index.year
    df_pivot["month"] = df_pivot.index.month
    
    if "Variación" in show_mode:
        # Calculate MoM variation of the raw series
        df_pivot["value"] = mom_series
        colorscale = "RdBu"
        zmid = 0
        hover_fmt = "%{z:+.1f}%"
    else:
        colorscale = "Viridis"
        zmid = None
        hover_fmt = "%{z:,.1f}"
        
    df_pivot = df_pivot.dropna().pivot(index="year", columns="month", values="value")
    
    # Clean up column names to Spanish Months
    df_pivot.columns = [MONTHS_ES[m-1] for m in df_pivot.columns]
    
    # Sort years descending (most recent first)
    df_pivot = df_pivot.sort_index(ascending=False)
    
    if not df_pivot.empty:
        fig_heat = go.Figure(data=go.Heatmap(
            z=df_pivot.values,
            x=df_pivot.columns,
            y=df_pivot.index,
            colorscale=colorscale,
            zmid=zmid,
            hovertemplate="Año: %{y}<br>Mes: %{x}<br>Valor: " + hover_fmt + "<extra></extra>",
            colorbar=dict(title="Valor Real" if "Valores" in show_mode else "Var MoM (%)")
        ))
        
        fig_heat = base_layout(fig_heat, f"Histórico Anual vs Mensual — {format_uid(sel_col, uid_to_name)}", height=380)
        fig_heat.update_layout(
            xaxis=dict(title="Mes Calendario"),
            yaxis=dict(title="Año", type="category"),
            margin=dict(l=60, r=40, t=50, b=50)
        )
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("No hay suficientes observaciones históricas cruzadas para construir la matriz térmica.")
