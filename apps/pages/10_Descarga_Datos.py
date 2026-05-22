"""Page 10: Centro de Descargas de Datos e Informes."""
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
import streamlit as st

from apps.dashboard import load_indicators, load_imaef, load_correlations

st.title("Descarga de Datos e Informes")
st.caption(
    "Centro de descargas unificado para exportar bases de datos en formato CSV y descargar boletines en HTML."
)

# ─── Load Data ───────────────────────────────────────────────────────────────

indicators = load_indicators()
imaef = load_imaef()
corrs = load_correlations()

# Get roots
ROOT_DIR = Path(__file__).resolve().parents[2]
latest_html = ROOT_DIR / "data" / "reports" / "boletin_latest.html"

# ─── Premium UI Center ───────────────────────────────────────────────────────

st.info(
    "📥 **Centro de Datos Abiertos:** Este módulo permite exportar todos los resultados e indicadores analizados "
    "en el dashboard para realizar análisis externos o auditorías en Excel, R, Python o Stata. "
    "También podés descargar el Boletín Ejecutivo de Coyuntura para lectura offline."
)

c1, c2 = st.columns(2)

with c1:
    st.markdown("### 📄 Boletín de Coyuntura Offline")
    st.markdown(
        "Descargá el último Boletín Ejecutivo de Coyuntura generado automáticamente en HTML. "
        "Contiene el reporte ejecutivo completo, gráficos interactivos integrados y conclusiones clave "
        "para compartir de forma directa."
    )
    
    if latest_html.exists():
        with open(latest_html, "rb") as fh:
            html_bytes = fh.read()
            
        st.download_button(
            label="💾 Descargar Boletín de Coyuntura (HTML)",
            data=html_bytes,
            file_name="boletin_coyuntura_tdf.html",
            mime="text/html",
            use_container_width=True
        )
    else:
        st.warning("⚠️ Boletín `boletin_latest.html` no encontrado en `data/reports/`. Ejecutá el generador de boletines.")

with c2:
    st.markdown("### 📊 Dataset de Indicadores Mensuales")
    st.markdown(
        "Exportá la base completa de indicadores de Tierra del Fuego transformados y alineados "
        "mensualmente. Es el panel base (`indicators_m`) que alimenta directamente al Filtro de Kalman."
    )
    
    if indicators is not None and not indicators.empty:
        csv_ind = indicators.to_csv()
        st.download_button(
            label="💾 Descargar Indicadores (CSV)",
            data=csv_ind,
            file_name="indicadores_mensuales_tdf.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.warning("⚠️ Sin indicadores disponibles para exportación.")

st.divider()

c3, c4 = st.columns(2)

with c3:
    st.markdown("### 📈 Historial y Factores del IMAEF")
    st.markdown(
        "Descargá el archivo completo con el nivel mensual del IMAEF, las variaciones interanuales (YoY) "
        "y la descomposición estandarizada de los tres factores latentes."
    )
    
    if imaef is not None and not imaef.empty:
        csv_imaef = imaef.to_csv()
        st.download_button(
            label="💾 Descargar IMAEF y Factores (CSV)",
            data=csv_imaef,
            file_name="imaef_mensual_factores.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.warning("⚠️ Sin datos del IMAEF disponibles para exportación.")

with c4:
    st.markdown("### 🔗 Matriz de Correlaciones Rezagadas")
    st.markdown(
        "Exportá la base completa de coeficientes de correlación cruzada Pearson (r), p-values, "
        "rezago en meses (lag) y recuentos de observaciones concurrentes (N) calculada sobre todo el panel."
    )
    
    if corrs is not None and not corrs.empty:
        csv_corrs = corrs.to_csv(index=False)
        st.download_button(
            label="💾 Descargar Correlaciones (CSV)",
            data=csv_corrs,
            file_name="correlaciones_rezagadas_tdf.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.warning("⚠️ Sin datos de correlaciones disponibles para exportación.")
