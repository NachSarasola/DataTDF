"""Page 2: Frescura del Panel y Alertas de Coyuntura."""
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

from apps.dashboard import load_indicators, load_modeling_transforms
from tdf_pipeline.reporting.design_system import (
    CUSTOM_CSS,
    get_uid_to_name_mapping,
    format_uid,
    COLORS,
)

st.title("Frescura de Datos y Alertas de Coyuntura")
st.caption(
    "Monitoreo en tiempo real de la actualización del panel mensual y detección estadística de desvíos (sorpresas)."
)

# ─── Load Data ───────────────────────────────────────────────────────────────

indicators = load_indicators()
transforms = load_modeling_transforms()

if indicators is None or indicators.empty or transforms is None or transforms.empty:
    st.warning("Sin datos de indicadores o transformaciones. Ejecutá el pipeline completo.")
    st.stop()

# Spanish labels mapping
uid_to_name = get_uid_to_name_mapping(transforms)

# ─── Sidebar Controls (Perfectionist Improvements) ──────────────────────────
st.sidebar.markdown("### 🛠️ Ajustes de Alta Precisión")

ref_era = st.sidebar.selectbox(
    "Período de Referencia",
    ["Era Moderna (2015-2026) [Recomendado]", "Histórico Completo (2004-2026)"],
    index=0,
    help="Define el rango histórico para calcular la media y desvío estándar de los indicadores para la detección de sorpresas estadísticas."
)

opt_permits = st.sidebar.toggle(
    "Alinear Rezago de Permisos (t-2)",
    value=True,
    help="Desplaza los permisos de edificación 2 meses hacia atrás para sincronizar el trámite administrativo con el inicio de obra física real en la frescura y sorpresas."
)

opt_energy = st.sidebar.toggle(
    "Filtrar Ruido Térmico en Energía",
    value=True,
    help="Aplica un ajuste estacional mensual a la demanda de electricidad para eliminar los picos extremos de calefacción invernal en la frescura y sorpresas."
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
    # We restrict history for Z-score calculation to post-2015
    # Note: Keep the full history in indicators_work for shifted values, but we can filter it here
    indicators_work = indicators_work[indicators_work.index >= "2015-01-01"]

# Re-assign to indicators so all downstream freshness checks and surprise alerts use the optimized data
indicators = indicators_work

# ─── Data Freshness (Semáforo) ───────────────────────────────────────────────

# Latest date in entire dataset
max_overall_date = indicators.index.max()
st.session_state.max_overall_date = max_overall_date

# Define theoretical lag for each source type
def get_standard_lag_months(row: pd.Series) -> int:
    is_q = bool(row.get("is_quarterly", False))
    src = str(row.get("source", ""))
    if "eph" in src or "curated" in src:
        return 6
    return 4 if is_q else 2

# Calculate freshness and classify into cohorts for each variable
freshness_list = []
for _, row in transforms.iterrows():
    lbl = row["label"]
    if lbl not in indicators.columns:
        continue
    
    s = indicators[lbl].dropna()
    if s.empty:
        continue
        
    date_max = s.index.max()
    std_lag = get_standard_lag_months(row)
    
    # Calculate months behind max_overall_date
    delta_months = (max_overall_date.year - date_max.year) * 12 + (max_overall_date.month - date_max.month)
    
    status = "🟢 Disponible"
    if delta_months > std_lag:
        status = "🔴 Demorado"
    elif delta_months > 0:
        status = "🟡 En Espera"
        
    # Classification by latency cohort
    if delta_months > 12:
        group_cohort = "Grupo C: Históricos / Discontinuados (Inactivos)"
        group_color = "#95a5a6"
    elif delta_months > 3:
        group_cohort = "Grupo B: Estructurales (Latencia Media)"
        group_color = "#e8a240"
    else:
        group_cohort = "Grupo A: Alta Frecuencia (Activos)"
        group_color = "#1b9e77"
        
    freshness_list.append({
        "Variable": lbl,
        "Nombre": format_uid(lbl, uid_to_name),
        "Bloque": str(row["block"]).replace("_", " ").title(),
        "Último Dato": date_max,
        "Rezago (Meses)": delta_months,
        "Rezago Permitido": std_lag,
        "Estado": status,
        "Grupo Cohorte": group_cohort,
        "Grupo Color": group_color,
    })

freshness_df = pd.DataFrame(freshness_list)

# ─── KPI Metrics ─────────────────────────────────────────────────────────────

# Filter out discontinued/inactive datasets (Group C) to avoid false-positive alerts
active_freshness_df = freshness_df[freshness_df["Grupo Cohorte"] != "Grupo C: Históricos / Discontinuados (Inactivos)"]

total_vars = len(active_freshness_df)
ok_vars = sum(active_freshness_df["Estado"] == "🟢 Disponible")
waiting_vars = sum(active_freshness_df["Estado"] == "🟡 En Espera")
delayed_vars = sum(active_freshness_df["Estado"] == "🔴 Demorado")

coverage_pct = (ok_vars + waiting_vars) / total_vars * 100 if total_vars > 0 else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fecha Máxima de Panel", max_overall_date.strftime("%b %Y").upper())
c2.metric("Cobertura de Datos", f"{coverage_pct:.1f}%", f"{ok_vars} de {total_vars} activos")
c3.metric("Datos en Espera (🟡)", waiting_vars)
c4.metric("Alertas / Demoras (🔴)", delayed_vars, delta=f"{delayed_vars} demorados" if delayed_vars > 0 else "Panel al día", delta_color="inverse")

st.caption("⚠️ *Nota: Las métricas de cobertura y alertas monitorean estrictamente los indicadores activos (Grupo A y B). Los datos históricos y discontinuados (Grupo C) se excluyen de este cómputo para evitar falsos positivos.*")

# ─── Statistical Surprises (Alertas de Coyuntura) ───────────────────────────

st.divider()
st.subheader("Alertas y Sorpresas de Coyuntura")
st.markdown(
    "Detección automática de variables de alta frecuencia y estructurales (Grupo A y B) que experimentaron desvíos significativos "
    "en sus publicaciones más recientes dentro del panel de modelado. "
    "Los desvíos se miden en términos de variaciones de desvío estándar (Z-score)."
)

# Interactive Z-score threshold slider
z_threshold = st.slider(
    "Sensibilidad de la Alerta (Desvío Mínimo σ)",
    min_value=1.0,
    max_value=3.0,
    value=1.5,
    step=0.1,
    help="Define el umbral de desvío estándar (Z-score) para considerar una variación como una sorpresa estadística significativa."
)

surprises = []
for _, row in transforms.iterrows():
    lbl = row["label"]
    if lbl not in indicators.columns:
        continue
    
    s = indicators[lbl].dropna()
    if len(s) < 24:
        continue
        
    # Calculate historical stats (excluding the last observation to prevent leakage)
    history = s.iloc[:-1]
    mu, sd = history.mean(), history.std()
    if sd == 0 or np.isnan(sd):
        continue
        
    latest_val = s.iloc[-1]
    latest_date = s.index[-1]
    
    # Exclude historical datasets (lag > 12 months) and restrict to recent publications
    lag_from_max = (max_overall_date.year - latest_date.year) * 12 + (max_overall_date.month - latest_date.month)
    if lag_from_max > 4:
        continue
        
    z = (latest_val - mu) / sd
    
    # Growth description
    tcode = row["transform_code"]
    val_formatted = ""
    if tcode == 2:  # log-difference (approx MoM %)
        val_formatted = f"{latest_val*100:+.2f}% MoM"
    elif tcode == 4:  # difference (e.g. rate change)
        val_formatted = f"{latest_val:+.2f} pp"
    else:
        val_formatted = f"{latest_val:+.2f}"
        
    surprises.append({
        "label": lbl,
        "name": format_uid(lbl, uid_to_name),
        "block": str(row["block"]).replace("_", " ").title(),
        "date": latest_date,
        "value": latest_val,
        "value_str": val_formatted,
        "z_score": z,
    })

surprises_df = pd.DataFrame(surprises)
if not surprises_df.empty:
    surprises_df["abs_z"] = surprises_df["z_score"].abs()
    surprises_df = surprises_df.sort_values("abs_z", ascending=False).reset_index(drop=True)
    
    pos_surprises = surprises_df[surprises_df["z_score"] >= z_threshold].head(3)
    neg_surprises = surprises_df[surprises_df["z_score"] <= -z_threshold].head(3)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"<h4 style='color:#27ae60;'>🟢 Top Novedades Expansivas (Sorpresas ≥ +{z_threshold:.1f} σ)</h4>", unsafe_allow_html=True)
        if not pos_surprises.empty:
            for _, r in pos_surprises.iterrows():
                st.markdown(f"""
                <div class="kpi-card" style="margin-bottom:12px; border-left: 5px solid #27ae60;">
                    <div class="kpi-label">{r['name']} — Bloque {r['block']} ({r['date'].strftime('%b %Y')})</div>
                    <div class="kpi-value" style="color:#27ae60;">{r['value_str']}</div>
                    <div class="kpi-delta" style="color:#27ae60; font-weight:600;">Expansión significativa (Desvío: {r['z_score']:+.1f} σ)</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("Sin sorpresas expansivas significativas en este mes.")
            
    with col2:
        st.markdown(f"<h4 style='color:#e74c3c;'>🔴 Top Alertas Recesivas (Sorpresas ≤ -{z_threshold:.1f} σ)</h4>", unsafe_allow_html=True)
        if not neg_surprises.empty:
            for _, r in neg_surprises.iterrows():
                st.markdown(f"""
                <div class="kpi-card" style="margin-bottom:12px; border-left: 5px solid #e74c3c;">
                    <div class="kpi-label">{r['name']} — Bloque {r['block']} ({r['date'].strftime('%b %Y')})</div>
                    <div class="kpi-value" style="color:#e74c3c;">{r['value_str']}</div>
                    <div class="kpi-delta" style="color:#e74c3c; font-weight:600;">Contracción significativa (Desvío: {r['z_score']:+.1f} σ)</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("Sin alertas recesivas significativas en este mes.")
else:
    st.info("No se encontraron novedades o desvíos estadísticos significativos en las últimas publicaciones.")

# ─── Visual Grid (Semáforo de Datos Segmentado) ──────────────────────────────

st.divider()
st.subheader("Semáforo de Disponibilidad Segmentado por Latencia")
st.markdown(
    "A continuación se presenta la grilla de disponibilidad estructurada por cohortes de latencia. "
    "Esto permite enfocar la atención en el núcleo de **Alta Frecuencia (Grupo A)** que marca el ritmo actual, "
    "separándolo de las variables **Estructurales (Grupo B)** y los datos **Históricos/Inactivos (Grupo C)**."
)

# Build a wide grid for the last 6 months
recent_months = pd.date_range(end=max_overall_date, periods=6, freq="MS")[::-1]
month_cols_str = [m.strftime("%Y-%m") for m in recent_months]

grid_rows = []
for _, r in freshness_df.iterrows():
    lbl = r["Variable"]
    s = indicators[lbl].dropna()
    row_dict = {
        "Indicador / Variable": r["Nombre"],
        "Bloque": r["Bloque"],
        "Grupo": r["Grupo Cohorte"],
    }
    for m, m_str in zip(recent_months, month_cols_str):
        if m in s.index:
            row_dict[m_str] = "🟢 Disponible"
        else:
            delta = (m.year - r["Último Dato"].year) * 12 + (m.month - r["Último Dato"].month)
            if delta > r["Rezago Permitido"]:
                row_dict[m_str] = "🔴 Demorado"
            else:
                row_dict[m_str] = "🟡 En Espera"
    grid_rows.append(row_dict)

grid_df = pd.DataFrame(grid_rows)

# Custom cell coloring function for Streamlit Dataframe
def style_status_cells(val):
    if val == "🟢 Disponible":
        return "background-color: #e8f8ef; color: #27ae60; font-weight: 500;"
    elif val == "🟡 En Espera":
        return "background-color: #fef5e7; color: #f39c12; font-weight: 500;"
    elif val == "🔴 Demorado":
        return "background-color: #fdedec; color: #e74c3c; font-weight: 700;"
    return ""

# Active Indicators Table
st.markdown("### 🚀 Panel de Indicadores Activos (Grupo A y B)")
st.markdown(
    "Grilla de disponibilidad para las variables mensuales y trimestrales activas de alta frecuencia y estructurales. "
    "Constituye el núcleo del termómetro económico de Tierra del Fuego."
)

active_grid_df = grid_df[grid_df["Grupo"].isin([
    "Grupo A: Alta Frecuencia (Activos)",
    "Grupo B: Estructurales (Latencia Media)"
])].drop(columns=["Grupo"])

if not active_grid_df.empty:
    st.dataframe(
        active_grid_df.style.map(style_status_cells, subset=month_cols_str),
        use_container_width=True,
        height=450
    )
else:
    st.caption("No hay variables activas en las cohortes A y B.")

# Discontinued Historical Expandable Section
st.markdown("---")
with st.expander("📜 Ver Datos Históricos / Discontinuados (Grupo C — No influyen en alertas)"):
    st.markdown(
        "Estas variables corresponden a series históricas o discontinuadas que ya no se actualizan en las fuentes originales, "
        "pero se preservan en la base de datos para análisis histórico de largo plazo y calibración del modelo."
    )
    df_c = grid_df[grid_df["Grupo"] == "Grupo C: Históricos / Discontinuados (Inactivos)"].drop(columns=["Grupo"])
    if not df_c.empty:
        st.dataframe(
            df_c.style.map(style_status_cells, subset=month_cols_str),
            use_container_width=True,
            height=300
        )
    else:
        st.caption("No hay variables inactivas en esta cohorte.")

# Explanatory card
st.markdown("""
<div class="info-card">
    <strong>Guía de Latencias y Semáforo:</strong><br>
    <ul>
        <li>🟢 <strong>Disponible:</strong> El dato ha sido publicado y está cargado correctamente en el modelo.</li>
        <li>🟡 <strong>En Espera:</strong> El dato aún no se publica pero se encuentra dentro de la latencia estándar de la fuente.</li>
        <li>🔴 <strong>Demorado:</strong> La variable lleva más meses de rezago que el estándar teórico de su fuente (alerta de ingesta).</li>
    </ul>
</div>
""", unsafe_allow_html=True)
