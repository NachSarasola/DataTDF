"""Page 11: About — Methodology explanation and references."""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root and src/ to sys.path to enable absolute imports on Streamlit Cloud
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

import streamlit as st

from tdf_pipeline.reporting.design_system import render_glossary_html, GLOSSARY

st.set_page_config(page_title="Acerca de", page_icon="📖", layout="wide")

st.title("Acerca de este Dashboard")
st.caption("Metodología, referencias académicas y glosario de términos.")

# ─── Methodology ─────────────────────────────────────────────────────────────

st.divider()
st.subheader("Metodología")

st.markdown("""
### Dynamic Factor Model (DFM) de Frecuencia Mixta

Este dashboard presenta los resultados de un **Dynamic Factor Model (DFM)** aplicado a la economía de Tierra del Fuego.
El modelo extrae un **factor común no observado** que sintetiza la información de decenas de indicadores mensuales
(empleo, turismo, industria, comercio, etc.) para producir una estimación en tiempo real del VAB trimestral.

#### ¿Por qué un DFM?

1. **Datos desbalanceados**: Los indicadores se publican en momentos distintos. El DFM maneja "jagged edges" naturalmente.
2. **Frecuencia mixta**: Combina datos mensuales (IMAEF, empleo) con datos trimestrales (VAB/PGB) sin necesidad de interpolación.
3. **Nowcasting**: Proyecta el VAB antes de su publicación oficial usando la información más reciente.

#### Mariano-Murasawa (2003)

La ecuación de Mariano-Murasawa permite estimar un factor latente cuando la variable target (VAB) es trimestral
y los predictores son mensuales. El truco: modelar el VAB como promedio de 3 meses del factor mensual.

$$y_t = \\alpha + \\beta \\cdot \\frac{1}{3}(F_t + F_{t-1} + F_{t-2}) + \\epsilon_t$$

Donde $y_t$ es el crecimiento del VAB trimestral y $F_t$ es el factor mensual no observado.

#### Kalman Filter

El filtro de Kalman estima recursivamente el estado del sistema (el factor) dado las observaciones ruidosas.
En cada paso:
- **Predicción**: proyecta el factor al siguiente período usando la dinámica del modelo.
- **Actualización**: corrige la predicción con la nueva observación, ponderando por la precisión relativa.

Las **bandas de confianza** (fan chart) reflejan la incertidumbre creciente a medida que nos alejamos del presente.

#### Bańbura-Modugno (2014) — News Decomposition

La descomposición de noticias responde: **¿qué dato movió el nowcast?**

Cada release de datos tiene una "sorpresa" (news = actual - expected) y un peso (loading del factor).
La contribución al cambio del nowcast es:

$$\\Delta \\text{Nowcast} = \\sum_i \\text{loading}_i \\times \\text{news}_i$$

Esto permite identificar qué indicadores son los principales impulsores de la revisión.
""", unsafe_allow_html=True)

# ─── Model Pipeline ──────────────────────────────────────────────────────────

st.divider()
st.subheader("Pipeline de Estimación")

st.markdown("""
1. **Ingesta**: Se descargan datos del IPIEC, BEM y fuentes nacionales (INDEC, BCRA).
2. **Transformación**: Cada serie se transforma (log, pct_change, YoY) según su propiedades estadísticas.
3. **Modelado**: Se estima el DFM con EM algorithm + Kalman smoother.
4. **Nowcast**: Se proyecta el VAB del trimestre en curso usando datos disponibles.
5. **Evaluación**: Pseudo real-time backtesting compara DFM vs benchmarks (AR, bridge equations).
6. **Visualización**: Dashboard interactivo con charts y tablas.
""")

# ─── References ──────────────────────────────────────────────────────────────

st.divider()
st.subheader("Referencias Académicas")

refs = [
    ("Mariano & Murasawa (2003)", "Forecasting Output Using the Dynamic Factor Model", "Journal of Business & Economic Statistics"),
    ("Bańbura & Modugno (2014)", "Maximum Likelihood Estimation of Factor Models on Datasets With Arbitrary Pattern of Missing Data", "Journal of Applied Econometrics"),
    ("Stock & Watson (2002)", "Macroeconomic Forecasting Using Diffusion Indexes", "Journal of Business & Economic Statistics"),
    ("Jordà (2005)", "Estimation and Inference of Impulse Responses by Local Projections", "American Economic Review"),
    ("Doz, Giannone & Reichlin (2012)", "A Quasi Maximum Likelihood Approach for Large, Approximate Dynamic Factor Models", "Review of Economics and Statistics"),
]

for authors, title, journal in refs:
    st.markdown(f"**{authors}** — *{title}*. {journal}.")

# ─── Glossary ────────────────────────────────────────────────────────────────

st.divider()
st.subheader("Glosario")
st.markdown(render_glossary_html(), unsafe_allow_html=True)

# ─── Credits ─────────────────────────────────────────────────────────────────

st.divider()
st.subheader("Créditos")
st.markdown("""
<div class="info-card">
    <strong>Desarrollo:</strong> TDF Economic Pipeline<br>
    <strong>Metodología:</strong> DFM-MF (Mariano-Murasawa 2003)<br>
    <strong>Fuentes:</strong> IPIEC, BEM, INDEC, BCRA<br>
    <strong>Tecnología:</strong> Python, Streamlit, Plotly, Pydantic
</div>
""", unsafe_allow_html=True)
