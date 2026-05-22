"""Demo: generates synthetic data and produces the full interactive dashboard v3.0.

Run with:
    python scripts/demo_dashboard.py

Opens a standalone HTML file with 12 interactive Plotly charts.
No server needed — just open in any browser.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from pathlib import Path

from tdf_pipeline.reporting.charts import (
    create_imaef_chart, create_nowcast_chart, create_waterfall_chart,
    create_correlation_heatmap, create_irf_chart, create_factor_contribution_chart,
    create_model_comparison_chart, create_kpi_cards,
)
from tdf_pipeline.reporting.advanced_charts import (
    create_fan_chart, create_gauge_chart, create_distribution_chart,
    create_calendar_heatmap, create_divergence_chart,
)
from tdf_pipeline.reporting.design_system import render_kpi_html

np.random.seed(42)
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "notebooks"
OUTPUT.mkdir(parents=True, exist_ok=True)


def generate_synthetic_data():
    """Generate realistic-looking synthetic data for demo purposes."""
    dates = pd.date_range("2004-01", "2026-04", freq="ME")
    n = len(dates)

    # IMAEF: trend + cycle + noise
    imaef_level = 100 + np.linspace(0, 30, n) + 5 * np.sin(2 * np.pi * np.arange(n) / 48) + np.cumsum(np.random.randn(n) * 0.3)

    factors = pd.DataFrame({
        "factor_demanda_interna": np.cumsum(np.random.randn(n) * 0.15) + 2 * np.sin(2 * np.pi * np.arange(n) / 36),
        "factor_turismo": np.cumsum(np.random.randn(n) * 0.1) + 3 * np.sin(2 * np.pi * np.arange(n) / 12),
        "factor_industria_hidrocarburos": np.cumsum(np.random.randn(n) * 0.12) + 1.5 * np.sin(2 * np.pi * np.arange(n) / 60),
        "imaef_factor": np.random.randn(n) * 0.3,
        "imaef_level": imaef_level,
        "imaef_yoy": np.random.randn(n) * 0.5,
    }, index=dates)

    # Nowcast: quarterly projections with CI
    quarters = pd.period_range("2018-Q1", "2026-Q2", freq="Q")
    nq = len(quarters)
    nowcast = pd.DataFrame({
        "target_quarter": [str(q) for q in quarters],
        "nowcast": np.random.randn(nq) * 0.02 + 0.01,
        "ci_low": np.random.randn(nq) * 0.02 - 0.03,
        "ci_high": np.random.randn(nq) * 0.02 + 0.03,
        "pgb_growth_actual": np.where(np.random.rand(nq) > 0.3, np.random.randn(nq) * 0.02 + 0.01, np.nan),
    })

    # News: indicator contributions to nowcast revision
    news = pd.DataFrame({
        "indicator": ["Supermercados", "Gas natural", "Frontera SS", "IIBB", "Construccion",
                      "Empleo", "Electricidad", "Exportaciones", "Depositos", "Turismo"],
        "contribution": [0.015, -0.008, 0.012, 0.005, -0.003, 0.007, -0.002, 0.004, -0.001, 0.009],
        "news": [0.018, -0.010, 0.014, 0.006, -0.004, 0.009, -0.003, 0.005, -0.002, 0.011],
        "delta_nowcast": 0.036,
        "month": ["2026-03"] * 10,
    })

    # Correlation matrix
    names = ["Supermercados", "Gas", "Frontera", "IIBB", "Construccion", "Empleo", "Electricidad", "Exportaciones", "Depositos", "Turismo"]
    corr = pd.DataFrame(np.random.randn(10, 10) * 0.2, index=names, columns=names)
    np.random.seed(None)
    for i in range(10):
        corr.iloc[i, i] = 1.0
        for j in range(i + 1, 10):
            corr.iloc[j, i] = corr.iloc[i, j]

    # IRF: impulse response over 12 months
    irf = pd.DataFrame({
        "horizon": range(1, 13),
        "irf_value": [0.5, 0.8, 0.6, 0.3, 0.1, -0.1, -0.2, -0.1, 0.0, 0.1, 0.05, 0.0],
        "lp_se": [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7],
    })

    # Model evaluation
    eval_tbl = pd.DataFrame({
        "model": ["Random Walk", "Bridge", "DFM"],
        "rmsfe": [0.025, 0.018, 0.012],
        "mafe": [0.020, 0.014, 0.009],
        "directional_accuracy": [0.45, 0.55, 0.65],
    })

    return factors, nowcast, news, corr, irf, eval_tbl


def slugify(text: str) -> str:
    """Convert text to URL-safe slug."""
    text = text.lower().replace(" ", "-")
    return re.sub(r"[^a-z0-9-]", "", text)


def build_demo_html(factors, nowcast, news, corr, irf, eval_tbl):
    """Build standalone HTML with all charts and explanations."""

    # Define charts with descriptions
    charts = [
        ("IMAEF Nivel y Factores", create_imaef_chart(factors),
         "Índice mensual de actividad económica. Base 2004-2010 = 100. Los 3 factores muestran demanda interna, turismo e industria."),
        ("Nowcast VAB — Fan Chart", create_fan_chart(nowcast),
         "Bandas de confianza del Kalman filter (50%, 70%, 90%). Más ancho = más incertidumbre. Estándar en bancos centrales."),
        ("Nowcast VAB — Barras", create_nowcast_chart(nowcast),
         "Proyección trimestral del VAB vs valores observados. Barras naranjas = nowcast, azules = observado."),
        ("News Decomposition", create_waterfall_chart(news),
         "Qué indicador movió el nowcast y cuánto. Cada barra es la contribución de una release de datos."),
        ("Matriz de Correlaciones", create_correlation_heatmap(corr),
         "Correlaciones entre indicadores. Rojo = negativa, Azul = positiva. Diagonal = 1 por definición."),
        ("Impulse Response Function", create_irf_chart(irf),
         "Respuesta de un indicador ante un shock de otro (método Jordà 2005). Banda sombreada = IC 90%."),
        ("Contribución de Factores", create_factor_contribution_chart(factors),
         "Cuánto aporta cada factor al IMAEF a lo largo del tiempo. Área apilada."),
        ("Comparación de Modelos", create_model_comparison_chart(eval_tbl, metric="rmsfe"),
         "RMSFE: error cuadrático medio. Menor es mejor. El DFM debería ganar a los benchmarks."),
        ("Gauge — Señal de Actividad", create_gauge_chart(factors["imaef_level"].iloc[-1], factors["imaef_level"]),
         "Posición del IMAEF actual en la distribución histórica. Rojo = recesión (<p25), Verde = expansión (>p75)."),
        ("Distribución del Factor IMAEF", create_distribution_chart(factors["imaef_factor"], current_value=factors["imaef_factor"].iloc[-1]),
         "Histograma + curva KDE del factor. Línea roja = valor actual. Percentil muestra qué tan extremo es."),
        ("Mapa de Calor — IMAEF YoY", create_calendar_heatmap(factors["imaef_yoy"]),
         "Variación interanual por año y mes. Verde = crecimiento, Rojo = contracción."),
        ("Brecha Nowcast vs Observado", create_divergence_chart(
            pd.Series(nowcast["nowcast"].values, index=pd.PeriodIndex(nowcast["target_quarter"], freq="Q").to_timestamp()),
            pd.Series(nowcast["pgb_growth_actual"].dropna().values, index=pd.PeriodIndex(nowcast.dropna(subset=["pgb_growth_actual"])["target_quarter"], freq="Q").to_timestamp()),
        ),
         "Diferencia entre proyección y realidad. Zona verde = dentro de ±2σ (no significativa). Fuera = señal de alerta."),
    ]

    # KPI cards
    kpis = create_kpi_cards(factors, nowcast, news)
    kpi_html = ""
    for kpi in kpis.values():
        kpi_html += render_kpi_html(kpi["label"], kpi["value"], kpi["delta"], kpi.get("delta_positive", True))

    # Charts HTML
    chart_html = ""
    for title, fig, desc in charts:
        plotly_json = fig.to_json()
        chart_html += f"""
        <div class="chart">
            <div class="chart-header">
                <h2>{title}</h2>
                <p class="chart-desc">{desc}</p>
            </div>
            <div class="chart-body">
                <div id="chart-{slugify(title)}"></div>
                <script>
                    Plotly.newPlot('chart-{slugify(title)}', {plotly_json}.data, {plotly_json}.layout, {{responsive: true}});
                </script>
            </div>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>IMAEF TDF — Dashboard Demo v3.0</title>
    <script src="https://cdn.plot.ly/plotly-3.0.0.min.js"></script>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: system-ui, -apple-system, sans-serif; background: #f0f2f5; color: #1a1a1a; }}
        header {{ background: linear-gradient(135deg, #2c5f8a 0%, #1a3d5c 100%); color: white; padding: 32px 0; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 0 24px; }}
        header h1 {{ font-size: 1.75rem; font-weight: 700; }}
        header p {{ margin-top: 4px; opacity: 0.85; font-size: 0.9rem; }}
        .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin: -24px 0 24px; position: relative; z-index: 10; }}
        .kpi-card {{ background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
        .kpi-label {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.5px; color: #666; margin-bottom: 8px; }}
        .kpi-value {{ font-size: 1.75rem; font-weight: 700; color: #2c5f8a; }}
        .kpi-delta {{ font-size: 0.85rem; margin-top: 4px; }}
        .chart {{ background: white; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 24px; overflow: hidden; }}
        .chart-header {{ padding: 16px 24px; border-bottom: 1px solid #eee; }}
        .chart-header h2 {{ font-size: 1.1rem; font-weight: 600; }}
        .chart-desc {{ font-size: 0.85rem; color: #666; margin-top: 4px; }}
        .chart-body {{ padding: 8px; }}
        footer {{ text-align: center; padding: 32px; color: #888; font-size: 0.8rem; }}
        .badge {{ display: inline-block; background: rgba(255,255,255,0.2); padding: 4px 12px; border-radius: 20px; font-size: 0.75rem; margin-top: 8px; }}
        .info-card {{ background: #f8f9fa; border-left: 4px solid #2c5f8a; border-radius: 8px; padding: 16px 20px; margin-bottom: 16px; }}
        .info-card ul {{ margin-top: 8px; padding-left: 20px; }}
        .info-card li {{ margin-bottom: 4px; }}
    </style>
</head>
<body>
    <header>
        <div class="container">
            <h1>IMAEF — Índice Mensual de Actividad Económica Fueguina</h1>
            <p>Tierra del Fuego · DFM Frecuencia Mixta · Demo con datos sintéticos</p>
            <span class="badge">v3.0 · 12 charts · Multi-page Streamlit</span>
        </div>
    </header>
    <div class="container">
        <div class="kpi-row">{kpi_html}</div>
        <div class="info-card">
            <strong>Qué incluye esta demo:</strong>
            <ul>
                <li><strong>Fan Chart:</strong> Bandas de confianza del Kalman filter (estilo banco central)</li>
                <li><strong>Gauge:</strong> Semáforo de actividad (recesión/normal/expansión)</li>
                <li><strong>Calendar Heatmap:</strong> Mapa de calor año×mes tipo GitHub</li>
                <li><strong>Distribution Plot:</strong> Histograma + KDE con percentil actual</li>
                <li><strong>Divergence Chart:</strong> Brecha nowcast vs observado con bandas ±2σ</li>
                <li><strong>What-If Simulator:</strong> Ajustá pesos de factores en la app Streamlit</li>
                <li><strong>Regímenes Económicos:</strong> Clasificación automática en la app Streamlit</li>
            </ul>
        </div>
        {chart_html}
    </div>
    <footer>
        Metodología: Mariano-Murasawa (2003), Bańbura-Modugno (2014) · Fuente: IPIEC TDF
    </footer>
</body>
</html>"""


def main():
    print("Generating synthetic data...")
    factors, nowcast, news, corr, irf, eval_tbl = generate_synthetic_data()

    print("Building interactive dashboard v3.0...")
    html = build_demo_html(factors, nowcast, news, corr, irf, eval_tbl)

    output_path = OUTPUT / "demo_dashboard.html"
    output_path.write_text(html, encoding="utf-8")
    print(f"\nDashboard saved to: {output_path}")
    print("Open it in your browser to explore!")

    kpis = create_kpi_cards(factors, nowcast, news)
    print("\nKPIs:")
    for kpi in kpis.values():
        print(f"  {kpi['label']}: {kpi['value']} ({kpi['delta']})")


if __name__ == "__main__":
    main()
