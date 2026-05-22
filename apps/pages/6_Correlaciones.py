"""Page 6: Matriz de Correlaciones y Descubrimientos Cíclicos."""
from __future__ import annotations

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

from apps.dashboard import load_correlations, load_modeling_transforms
from tdf_pipeline.reporting.design_system import (
    get_uid_to_name_mapping,
    format_uid,
    COLORS,
    base_layout,
)

st.title("Matriz de Correlaciones y Descubrimientos")
st.caption(
    "Exploración sistemática del panel econométrico. Permite filtrar por tipo de relación, significatividad y rezagos."
)

# ─── Load Data ───────────────────────────────────────────────────────────────

corrs_df = load_correlations()
transforms = load_modeling_transforms()

if corrs_df is None or corrs_df.empty or transforms is None or transforms.empty:
    st.warning("Sin datos de correlaciones o transformaciones. Ejecutá el pipeline completo.")
    st.stop()

# Spanish labels mapping
uid_to_name = get_uid_to_name_mapping(transforms)

# ─── CRITICAL: Key Findings / Perlas Económicas (Al tope) ─────────────────────

st.markdown("""
<div style="background-color: #ebf5fb; border-left: 5px solid #2980b9; border-radius: 8px; padding: 20px 24px; margin-bottom: 24px;">
    <h4 style="color: #2c3e50; margin-top: 0; margin-bottom: 12px; font-weight: 700;">
        💡 Descubrimientos Cíclicos e Insights No Obvios (Perlas Económicas)
    </h4>
    <p style="font-size: 0.9rem; color: #34495e; line-height: 1.5; margin-bottom: 16px;">
        Los modelos econométricos revelan dinámicas de transmisión inter-sectorial en Tierra del Fuego que van más allá 
        de lo evidente. A continuación se detallan <strong>cuatro hallazgos robustos y no obvios</strong> fundamentados 
        en los datos empíricos depurados del panel, con rezagos temporales predictivos significativos (p &lt; 0.05):
    </p>
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px;">
        <div style="background: white; border-radius: 6px; padding: 16px; border: 1px solid #d5dbdb; box-shadow: 0 1px 3px rgba(0,0,0,0.02);">
            <span style="background-color: #e8f8ef; color: #27ae60; font-size: 0.75rem; font-weight: 700; padding: 4px 8px; border-radius: 12px; text-transform: uppercase;">1. Canal de Crédito</span>
            <h5 style="margin: 8px 0 6px 0; color: #2c3e50; font-weight: 600;">Préstamos → Empleo Industrial</h5>
            <p style="margin: 0; font-size: 0.8rem; color: #7f8c8d; line-height: 1.4;">
                <strong>Lag: +3 meses</strong> · <em>r = +0.563</em> (p < 0.0001)<br>
                El crédito bancario real precede en un trimestre a la expansión de nóminas fabriles en las terminales electrónicas y metalúrgicas.
            </p>
        </div>
        <div style="background: white; border-radius: 6px; padding: 16px; border: 1px solid #d5dbdb; box-shadow: 0 1px 3px rgba(0,0,0,0.02);">
            <span style="background-color: #fdf2e9; color: #d35400; font-size: 0.75rem; font-weight: 700; padding: 4px 8px; border-radius: 12px; text-transform: uppercase;">2. Derrame Salarial</span>
            <h5 style="margin: 8px 0 6px 0; color: #2c3e50; font-weight: 600;">Personal Electrónica → Empleo Comercio</h5>
            <p style="margin: 0; font-size: 0.8rem; color: #7f8c8d; line-height: 1.4;">
                <strong>Lag: +2 meses</strong> · <em>r = +0.308</em> (p = 0.004)<br>
                La contratación de operarios industriales se derrama rápidamente (en 60 días) en la contratación minorista local por efecto de ingreso.
            </p>
        </div>
        <div style="background: white; border-radius: 6px; padding: 16px; border: 1px solid #d5dbdb; box-shadow: 0 1px 3px rgba(0,0,0,0.02);">
            <span style="background-color: #f5eef8; color: #8e44ad; font-size: 0.75rem; font-weight: 700; padding: 4px 8px; border-radius: 12px; text-transform: uppercase;">3. Pulso Logístico</span>
            <h5 style="margin: 8px 0 6px 0; color: #2c3e50; font-weight: 600;">Frontera → Supermercados</h5>
            <p style="margin: 0; font-size: 0.8rem; color: #7f8c8d; line-height: 1.4;">
                <strong>Lag: +4 meses</strong> · <em>r = +0.221</em> (p = 0.008)<br>
                El flujo de carga terrestre por San Sebastián anticipa picos en góndolas de supermercados, marcando el ciclo de abastecimiento de la isla.
            </p>
        </div>
        <div style="background: white; border-radius: 6px; padding: 16px; border: 1px solid #d5dbdb; box-shadow: 0 1px 3px rgba(0,0,0,0.02);">
            <span style="background-color: #fef9e7; color: #f1c40f; font-size: 0.75rem; font-weight: 700; padding: 4px 8px; border-radius: 12px; text-transform: uppercase;">4. Tracción Fiscal</span>
            <h5 style="margin: 8px 0 6px 0; color: #2c3e50; font-weight: 600;">Producción de TV → Recaudación IIBB</h5>
            <p style="margin: 0; font-size: 0.8rem; color: #7f8c8d; line-height: 1.4;">
                <strong>Lag: +1 mes</strong> · <em>r = +0.221</em> (p = 0.015)<br>
                La fabricación física industrial en Río Grande impacta de forma casi inmediata en los Ingresos Brutos liquidados del mes subsiguiente.
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Controls (Side-by-Side Filters) ─────────────────────────────────────────

st.subheader("Grilla Exploratoria de Correlaciones Cruzadas")
st.markdown(
    "Filtre y ordene los cruces de variables para desvelar dinámicas adicionales del panel."
)

col_f1, col_f2, col_f3, col_f4 = st.columns(4)

with col_f1:
    filter_relation = st.selectbox(
        "Tipo de Relación",
        options=["inter_sector", "intra_sector", "all"],
        index=0,  # Default: inter_sector to avoid obvious relationships
        format_func=lambda x: "Solo cruces inter-sectoriales (No obvios)" if x == "inter_sector"
        else "Dentro del mismo sector" if x == "intra_sector" else "Mostrar todo"
    )

with col_f2:
    filter_sig = st.checkbox(
        "Solo significativas (p < 0.05)",
        value=True,
        help="Filtra relaciones con significatividad estadística robusta."
    )

with col_f3:
    filter_lead = st.selectbox(
        "Sentido Temporal",
        options=["predictivo", "todos"],
        index=0,  # Default: predictivo (lag > 0)
        format_func=lambda x: "Líder / Predictivo (Rezago > 0)" if x == "predictivo" else "Todos los rezagos"
    )

with col_f4:
    search_query = st.text_input("Buscar variable (ej. supermerc, empleo)", key="var_search")

# ─── Filter Logic ────────────────────────────────────────────────────────────

filtered_df = corrs_df.copy()

if filter_relation != "all":
    filtered_df = filtered_df[filtered_df["relation_type"] == filter_relation]

if filter_sig:
    filtered_df = filtered_df[filtered_df["p_value"] < 0.05]

if filter_lead == "predictivo":
    filtered_df = filtered_df[filtered_df["lag_periods"] > 0]

if search_query:
    q = search_query.lower()
    filtered_df = filtered_df[
        filtered_df["predictor_series_uid"].str.lower().str.contains(q) |
        filtered_df["target_series_uid"].str.lower().str.contains(q)
    ]

# Sort by absolute correlation
filtered_df["abs_corr"] = filtered_df["corr"].abs()
filtered_df = filtered_df.sort_values("abs_corr", ascending=False).drop(columns=["abs_corr"])

# ─── Render Table ────────────────────────────────────────────────────────────

# Limit to top 100 relationships to keep Streamlit extremely fast and clean
display_df = filtered_df.head(100).copy()

if not display_df.empty:
    # Map raw codes to beautiful names
    display_df["Variable Predictora (Líder)"] = display_df["predictor_series_uid"].apply(lambda x: format_uid(x, uid_to_name))
    display_df["Variable Destino (Seguidora)"] = display_df["target_series_uid"].apply(lambda x: format_uid(x, uid_to_name))
    
    # Custom display columns
    show_df = display_df[[
        "Variable Predictora (Líder)",
        "Variable Destino (Seguidora)",
        "lag_periods",
        "corr",
        "p_value",
        "n_obs"
    ]].rename(columns={
        "lag_periods": "Rezago (Meses)",
        "corr": "Correlación (r)",
        "p_value": "Valor p",
        "n_obs": "Observaciones (N)"
    })
    
    st.dataframe(
        show_df.style.format({
            "Correlación (r)": "{:+.3f}",
            "Valor p": "{:.4f}"
        }),
        use_container_width=True,
        height=450
    )
else:
    st.info("No se encontraron correlaciones que cumplan con los filtros seleccionados.")
    
# ─── Interactive Plotly Scatter ──────────────────────────────────────────────
st.divider()
st.subheader("Visualizador de Dispersión e Histórico de Relaciones")
st.markdown(
    "Seleccioná un par predictor-target de la grilla anterior para graficar su dispersión cruzada."
)

if not filtered_df.empty:
    top_pair = filtered_df.iloc[0]
    p_var = top_pair["predictor_series_uid"]
    t_var = top_pair["target_series_uid"]
    lag_val = int(top_pair["lag_periods"])
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        sel_pred = st.selectbox(
            "Elegir Variable Predictora",
            options=sorted(filtered_df["predictor_series_uid"].unique()),
            index=0,
            format_func=lambda x: format_uid(x, uid_to_name)
        )
    with col_p2:
        # filter targets that are paired with the selected predictor
        paired_targets = filtered_df[filtered_df["predictor_series_uid"] == sel_pred]["target_series_uid"].unique()
        sel_tgt = st.selectbox(
            "Elegir Variable Destino",
            options=sorted(paired_targets),
            index=0,
            format_func=lambda x: format_uid(x, uid_to_name)
        )
        
    # Get relationship stats
    pair_stat = filtered_df[
        (filtered_df["predictor_series_uid"] == sel_pred) &
        (filtered_df["target_series_uid"] == sel_tgt)
    ]
    
    if not pair_stat.empty:
        best_row = pair_stat.iloc[0]
        lag_opt = int(best_row["lag_periods"])
        r_val = float(best_row["corr"])
        
        # Load indicators raw dataset
        from apps.dashboard import load_indicators
        indicators_raw = load_indicators()
        
        if indicators_raw is not None and sel_pred in indicators_raw.columns and sel_tgt in indicators_raw.columns:
            # Shift predictor series to align with target at lag_opt
            p_series = indicators_raw[sel_pred].shift(lag_opt)
            t_series = indicators_raw[sel_tgt]
            
            scatter_df = pd.DataFrame({"Predictor": p_series, "Target": t_series}).dropna()
            
            if not scatter_df.empty:
                fig_scat = go.Figure()
                fig_scat.add_trace(go.Scatter(
                    x=scatter_df["Predictor"],
                    y=scatter_df["Target"],
                    mode="markers",
                    marker=dict(color="#2c5f8a", size=7, opacity=0.7),
                    hovertemplate="Predictor (t): %{x:+.2f}<br>Target (t+" + str(lag_opt) + "): %{y:+.2f}<extra></extra>"
                ))
                
                # Add trend line
                slope, intercept = np.polyfit(scatter_df["Predictor"], scatter_df["Target"], 1)
                x_trend = np.linspace(scatter_df["Predictor"].min(), scatter_df["Predictor"].max(), 100)
                y_trend = slope * x_trend + intercept
                
                fig_scat.add_trace(go.Scatter(
                    x=x_trend,
                    y=y_trend,
                    mode="lines",
                    line=dict(color="#e74c3c", width=2),
                    name="Tendencia lineal",
                    hoverinfo="skip"
                ))
                
                fig_scat = base_layout(
                    fig_scat,
                    f"Dispersión Cruzada: {format_uid(sel_pred, uid_to_name)} (t) vs. {format_uid(sel_tgt, uid_to_name)} (t+{lag_opt})",
                    height=380
                )
                fig_scat.update_layout(
                    xaxis_title=f"Predictor Transformado: {format_uid(sel_pred, uid_to_name)} (t)",
                    yaxis_title=f"Target Transformado: {format_uid(sel_tgt, uid_to_name)} (t+{lag_opt})",
                    showlegend=False,
                    margin=dict(l=60, r=40, t=60, b=50)
                )
                
                st.plotly_chart(fig_scat, use_container_width=True)
                st.caption(f"Correlación lineal: r = {r_val:+.3f} con un rezago predictivo de {lag_opt} meses (N = {len(scatter_df)} meses).")
            else:
                st.info("No hay observaciones concurrentes suficientes para graficar la dispersión.")
else:
    st.caption("Filtre la tabla de arriba para habilitar el gráfico de dispersión.")
