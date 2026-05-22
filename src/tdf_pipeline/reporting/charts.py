"""Plotly chart generators for TDF Economic Pipeline.

All charts use shared constants from design_system.py.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from tdf_pipeline.reporting.design_system import (
    COLORS, FACTOR_COLORS, TEMPLATE, base_layout, hex_to_rgba,
)

logger = logging.getLogger(__name__)


def create_imaef_chart(
    imaef: pd.DataFrame,
    show_factors: bool = True,
    start_date: str | None = None,
    end_date: str | None = None,
) -> go.Figure:
    """IMAEF level + standardized factors with dual y-axis."""
    df = imaef.copy()
    df.index = pd.to_datetime(df.index)
    if start_date:
        df = df[df.index >= start_date]
    if end_date:
        df = df[df.index <= end_date]

    if show_factors:
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
            row_heights=[0.55, 0.45],
            subplot_titles=("IMAEF Nivel (base 2004-2010 = 100)", "Factores Estandarizados"),
        )
    else:
        fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["imaef_level"], name="IMAEF",
            line=dict(color=COLORS["primary"], width=2.5),
            fill="tozeroy", fillcolor="rgba(44, 95, 138, 0.1)",
            hovertemplate="%{x|%b %Y}<br>IMAEF: %{y:.1f}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_hline(y=100, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5,
                  annotation_text="Base 100", row=1, col=1)

    if show_factors:
        for fc in [c for c in df.columns if c.startswith("factor_")]:
            color = FACTOR_COLORS.get(fc, COLORS["neutral"])
            name = fc.replace("factor_", "").replace("_", " ").title()
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df[fc], name=name,
                    line=dict(color=color, width=1.5),
                    hovertemplate=f"%{{x|%b %Y}}<br>{name}: %{{y:.3f}}<extra></extra>",
                ),
                row=2, col=1,
            )
        fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"], opacity=0.3, row=2, col=1)

    return base_layout(fig, "IMAEF — Índice Mensual de Actividad Económica Fueguina", height=700)


def create_nowcast_chart(nowcast: pd.DataFrame, n_periods: int = 20) -> go.Figure:
    """VAB nowcast bar chart with Kalman CI error bars."""
    df = nowcast.tail(n_periods).copy()
    df["date"] = pd.PeriodIndex(df["target_quarter"], freq="Q").to_timestamp()
    has_actual = df["pgb_growth_actual"].notna()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["date"], y=df["nowcast"] * 100, name="Nowcast",
        marker_color=np.where(has_actual, COLORS["primary"], COLORS["secondary"]),
        hovertemplate="%{x|%Y-Q%q}<br>Nowcast: %{y:.1f}%<extra></extra>",
    ))
    if has_actual.any():
        a = df[has_actual]
        fig.add_trace(go.Bar(
            x=a["date"], y=a["pgb_growth_actual"] * 100, name="VAB Observado",
            marker_color=COLORS["primary_dark"],
            hovertemplate="%{x|%Y-Q%q}<br>Observado: %{y:.1f}%<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["nowcast"] * 100,
        error_y=dict(type="data", symmetric=False,
                     array=(df["ci_high"] - df["nowcast"]) * 100,
                     arrayminus=(df["nowcast"] - df["ci_low"]) * 100,
                     color=COLORS["neutral"], thickness=1.5, width=4),
        mode="markers", marker=dict(size=0, opacity=0), showlegend=False, hoverinfo="skip",
    ))

    fig = base_layout(fig, "Nowcast VAB Trimestral con Intervalos de Confianza (90%)", height=450)
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5)
    fig.update_yaxes(title="Variación t.a.t. (%)")
    fig.update_xaxes(title="Trimestre")
    return fig


def create_waterfall_chart(news: pd.DataFrame, top_n: int = 10, title: str | None = None) -> go.Figure:
    """News decomposition waterfall chart."""
    if news is None or news.empty or "contribution" not in news.columns:
        fig = go.Figure()
        fig.add_annotation(text="Sin datos de news decomposition", showarrow=False,
                          xref="paper", yref="paper", x=0.5, y=0.5)
        return base_layout(fig, "News Decomposition", height=400)

    df = news.reindex(news["contribution"].abs().sort_values(ascending=False).index).head(top_n)
    df = df.iloc[::-1]

    measures, y_vals, x_labels = [], [], []
    for _, row in df.iterrows():
        c = float(row["contribution"])
        x_labels.append(row["indicator"][:25])
        y_vals.append(c)
        measures.append("relative")

    delta_nc = news["delta_nowcast"].iloc[0] if "delta_nowcast" in news.columns else sum(y_vals)
    x_labels.append("Total")
    y_vals.append(delta_nc)
    measures.append("total")

    fig = go.Figure(go.Waterfall(
        name="Contribución", orientation="h", measure=measures, x=y_vals, y=x_labels,
        increasing=dict(marker=dict(color=COLORS["positive"])),
        decreasing=dict(marker=dict(color=COLORS["negative"])),
        totals=dict(marker=dict(color=COLORS["primary"])),
        texttemplate="%{x:+.3f}", textposition="outside",
        hovertemplate="%{y}<br>Contribución: %{x:+.4f}<extra></extra>",
    ))

    return base_layout(fig, title or f"News Decomposition — Δ Nowcast: {delta_nc:+.3f}",
                       height=max(400, len(x_labels) * 35))


def create_correlation_heatmap(corr_matrix: pd.DataFrame, title: str = "Matriz de Correlaciones") -> go.Figure:
    """Interactive correlation heatmap."""
    fig = go.Figure(go.Heatmap(
        z=corr_matrix.values, x=corr_matrix.columns, y=corr_matrix.index,
        colorscale="RdBu_r", zmin=-1, zmax=1,
        text=np.round(corr_matrix.values, 2), texttemplate="%{text:.2f}",
        textfont=dict(size=9),
        hovertemplate="X: %{x}<br>Y: %{y}<br>Corr: %{z:.3f}<extra></extra>",
        colorbar=dict(title="Correlación", thickness=15),
    ))
    fig = base_layout(fig, title, height=max(500, len(corr_matrix) * 25))
    fig.update_xaxes(tickangle=-45, tickfont=dict(size=8))
    fig.update_yaxes(tickfont=dict(size=8), autorange="reversed")
    return fig


def create_irf_chart(irf_data: pd.DataFrame, title: str = "Impulse Response Function") -> go.Figure:
    """IRF plot with confidence bands. Auto-detects column names."""
    horizon_col = "horizon" if "horizon" in irf_data.columns else irf_data.columns[0]
    response_col = "irf_value" if "irf_value" in irf_data.columns else "response"
    if response_col not in irf_data.columns:
        response_col = [c for c in irf_data.columns if c != horizon_col][0]

    fig = go.Figure()

    # Try to find or compute CI bands
    has_ci = False
    ci_low_col, ci_high_col = None, None
    if "lp_se" in irf_data.columns:
        irf_data = irf_data.copy()
        irf_data["ci_low"] = irf_data[response_col] - 1.645 * irf_data["lp_se"]
        irf_data["ci_high"] = irf_data[response_col] + 1.645 * irf_data["lp_se"]
        ci_low_col, ci_high_col = "ci_low", "ci_high"
        has_ci = True
    else:
        ci_candidates = [c for c in irf_data.columns if "ci" in c.lower() or "bound" in c.lower()]
        if len(ci_candidates) >= 2:
            ci_low_col, ci_high_col = ci_candidates[0], ci_candidates[1]
            has_ci = True

    if has_ci and ci_low_col and ci_high_col:
        fig.add_trace(go.Scatter(
            x=list(irf_data[horizon_col]) + list(irf_data[horizon_col][::-1]),
            y=list(irf_data[ci_high_col]) + list(irf_data[ci_low_col][::-1]),
            fill="toself", fillcolor="rgba(44, 95, 138, 0.15)",
            line=dict(color="rgba(255,255,255,0)"), hoverinfo="skip",
            showlegend=True, name="IC 90%",
        ))

    fig.add_trace(go.Scatter(
        x=irf_data[horizon_col], y=irf_data[response_col],
        mode="lines+markers", line=dict(color=COLORS["primary"], width=2.5),
        marker=dict(size=6), name="Respuesta",
        hovertemplate="Horizonte: %{x}<br>Respuesta: %{y:.4f}<extra></extra>",
    ))

    fig = base_layout(fig, title, height=400)
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5)
    fig.update_xaxes(title="Horizonte (meses)")
    fig.update_yaxes(title="Respuesta")
    return fig


def create_factor_contribution_chart(
    factors: pd.DataFrame, start_date: str | None = None, end_date: str | None = None,
) -> go.Figure:
    """Stacked area chart of factor contributions to IMAEF."""
    df = factors.copy()
    df.index = pd.to_datetime(df.index)
    if start_date:
        df = df[df.index >= start_date]
    if end_date:
        df = df[df.index <= end_date]

    fig = go.Figure()
    for fc in [c for c in df.columns if c.startswith("factor_")]:
        color = FACTOR_COLORS.get(fc, COLORS["neutral"])
        name = fc.replace("factor_", "").replace("_", " ").title()
        fig.add_trace(go.Scatter(
            x=df.index, y=df[fc], name=name, stackgroup="one", mode="lines",
            line=dict(width=0.5, color=color), fillcolor=hex_to_rgba(color, 0.6),
            hovertemplate=f"%{{x|%b %Y}}<br>{name}: %{{y:.3f}}<extra></extra>",
        ))

    fig = base_layout(fig, "Contribución de Factores al IMAEF", height=450)
    fig.update_xaxes(title="Período")
    fig.update_yaxes(title="Contribución estandarizada")
    return fig


def create_model_comparison_chart(eval_table: pd.DataFrame, metric: str = "rmsfe", title: str | None = None) -> go.Figure:
    """Bar chart comparing model forecast accuracy."""
    if eval_table is None or eval_table.empty:
        fig = go.Figure()
        fig.add_annotation(text="Sin datos de evaluación", showarrow=False,
                          xref="paper", yref="paper", x=0.5, y=0.5)
        return base_layout(fig, "Model Comparison", height=350)

    fig = go.Figure()
    model_col = eval_table.columns[0]
    if metric not in eval_table.columns:
        metric = eval_table.columns[1]

    colors_map = {"Random Walk": COLORS["neutral"], "Bridge": COLORS["secondary"], "DFM": COLORS["primary"]}
    for _, row in eval_table.iterrows():
        name = str(row[model_col])
        fig.add_trace(go.Bar(
            x=[name], y=[row[metric]], name=name,
            marker_color=colors_map.get(name, COLORS["neutral"]),
            hovertemplate=f"{name}<br>{metric}: %{{y:.4f}}<extra></extra>", showlegend=False,
        ))

    return base_layout(fig, title or f"Comparación de Modelos — {metric.upper()}", height=350)


def create_kpi_cards(imaef: pd.DataFrame | None, nowcast: pd.DataFrame | None, news: pd.DataFrame | None = None):
    """Compute KPI values for dashboard cards."""
    from typing import Any
    kpis: dict[str, dict[str, Any]] = {}

    if imaef is not None and not imaef.empty:
        df = imaef.copy()
        df.index = pd.to_datetime(df.index)
        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else last
        mom = last["imaef_level"] - prev["imaef_level"] if "imaef_level" in last else 0
        kpis["imaef_level"] = {
            "value": f'{last["imaef_level"]:.1f}' if "imaef_level" in last else "N/A",
            "label": "IMAEF Nivel", "delta": f"{mom:+.1f}", "delta_positive": mom >= 0,
        }
        if "imaef_yoy" in last and pd.notna(last["imaef_yoy"]):
            kpis["imaef_yoy"] = {
                "value": f'{last["imaef_yoy"]:+.2f}', "label": "IMAEF YoY",
                "delta": "", "delta_positive": last["imaef_yoy"] >= 0,
            }

    if nowcast is not None and not nowcast.empty:
        nc = nowcast.iloc[-1]
        nc_val = nc.get("nowcast", 0) * 100 if "nowcast" in nc else 0
        nc_q = nc.get("target_quarter", nc.get("year", "N/A"))
        ci_str = f'IC: [{nc.get("ci_low", 0)*100:+.1f}%, {nc.get("ci_high", 0)*100:+.1f}%]'
        kpis["nowcast"] = {
            "value": f"{nc_val:+.1f}%", "label": f"Nowcast {nc_q}",
            "delta": ci_str, "delta_positive": nc_val >= 0,
        }

    if news is not None and not news.empty:
        top = news.reindex(news["contribution"].abs().sort_values(ascending=False).index).iloc[0]
        kpis["top_contributor"] = {
            "value": str(top["indicator"])[:30], "label": "Top Contributor",
            "delta": f'Contrib: {top["contribution"]:+.4f}', "delta_positive": top["contribution"] >= 0,
        }
    return kpis


def create_diffusion_chart(di_df: pd.DataFrame, start_date: str | None = None) -> go.Figure:
    """DI histórico con bandas de fase y 3 líneas sectoriales.

    Expects columns: di_global_3m, di_demanda_3m, di_turismo_3m, di_industria_3m.
    Index is DatetimeIndex (monthly).
    """
    df = di_df.copy()
    df.index = pd.to_datetime(df.index)
    if start_date:
        df = df[df.index >= start_date]

    # Only plot months with reliable global DI
    complete = df[df["is_complete"]] if "is_complete" in df.columns else df

    fig = go.Figure()

    # Phase bands (drawn first, behind lines)
    x_fill = list(df.index) + list(df.index[::-1])
    fig.add_trace(go.Scatter(
        x=x_fill, y=[40.0] * len(df) + [0.0] * len(df),
        fill="toself", fillcolor="rgba(231,76,60,0.08)",
        line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
        showlegend=True, name="Contracción (<40%)",
    ))
    fig.add_trace(go.Scatter(
        x=x_fill, y=[60.0] * len(df) + [40.0] * len(df),
        fill="toself", fillcolor="rgba(243,156,18,0.08)",
        line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
        showlegend=True, name="Neutro (40-60%)",
    ))
    fig.add_trace(go.Scatter(
        x=x_fill, y=[100.0] * len(df) + [60.0] * len(df),
        fill="toself", fillcolor="rgba(39,174,96,0.08)",
        line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
        showlegend=True, name="Expansión (>60%)",
    ))

    # Reference line at 50%
    fig.add_hline(y=50, line_dash="dot", line_color=COLORS["neutral"],
                  opacity=0.6, annotation_text="50% (neutral)")

    # Sector lines (thin, dashed)
    sector_cfg = [
        ("di_demanda_3m", "Demanda Interna", COLORS["demanda"]),
        ("di_turismo_3m", "Turismo", COLORS["turismo"]),
        ("di_industria_3m", "Industria", COLORS["industria"]),
    ]
    for col, name, color in sector_cfg:
        if col in complete.columns:
            fig.add_trace(go.Scatter(
                x=complete.index, y=complete[col], name=name,
                line=dict(color=color, width=1.4, dash="dash"),
                hovertemplate=f"%{{x|%b %Y}}<br>{name}: %{{y:.0f}}%<extra></extra>",
            ))

    # Global DI — thick line
    if "di_global_3m" in complete.columns:
        fig.add_trace(go.Scatter(
            x=complete.index, y=complete["di_global_3m"],
            name="DI Global (3M MA)", line=dict(color=COLORS["primary"], width=2.5),
            hovertemplate="%{x|%b %Y}<br>DI Global: %{y:.0f}%<extra></extra>",
        ))
        # Highlight last point
        last = complete["di_global_3m"].dropna()
        if not last.empty:
            fig.add_trace(go.Scatter(
                x=[last.index[-1]], y=[last.iloc[-1]],
                mode="markers+text",
                marker=dict(color=COLORS["primary"], size=10),
                text=[f"{last.iloc[-1]:.0f}%"],
                textposition="top right",
                showlegend=False, hoverinfo="skip",
            ))

    fig = base_layout(fig, "Índice de Difusión Económica — TDF (media móvil 3 meses)", height=480)
    fig.update_yaxes(title="% de indicadores en expansión", range=[0, 105])
    fig.update_xaxes(title="")
    return fig


def create_sector_heatmap(di_df: pd.DataFrame) -> go.Figure:
    """Heatmap anual de fase por sector.

    Rows = 3 sectores, columns = años. Color encodes dominant phase that year.
    Only includes years with at least 6 complete months.
    """
    df = di_df.copy()
    df.index = pd.to_datetime(df.index)

    phase_score = {"expansion": 3, "slowdown": 2, "recovery": 1, "contraction": 0}
    phase_label = {3: "Expansión", 2: "Desaceleración", 1: "Recuperación", 0: "Contracción"}
    colorscale = [
        [0.00, "#e74c3c"], [0.33, "#e74c3c"],
        [0.33, "#f39c12"], [0.50, "#f39c12"],
        [0.50, "#3498db"], [0.67, "#3498db"],
        [0.67, "#27ae60"], [1.00, "#27ae60"],
    ]

    sectors = [
        ("phase_demanda", "Demanda"),
        ("phase_turismo", "Turismo"),
        ("phase_industria", "Industria"),
    ]

    df["year"] = df.index.year
    df_complete = df[df["is_complete"]] if "is_complete" in df.columns else df
    years = sorted(df_complete["year"].unique())

    z, text_vals = [], []
    for col, _ in sectors:
        if col not in df_complete.columns:
            z.append([np.nan] * len(years))
            text_vals.append(["N/D"] * len(years))
            continue
        row_z, row_t = [], []
        for yr in years:
            yr_phases = df_complete.loc[df_complete["year"] == yr, col].dropna()
            if len(yr_phases) < 6:
                row_z.append(np.nan)
                row_t.append("N/D")
            else:
                scores = yr_phases.map(phase_score)
                dominant_score = int(scores.mode().iloc[0])
                row_z.append(dominant_score)
                row_t.append(phase_label[dominant_score])
        z.append(row_z)
        text_vals.append(row_t)

    sector_labels = [label for _, label in sectors]
    fig = go.Figure(go.Heatmap(
        z=z, x=years, y=sector_labels,
        text=text_vals, texttemplate="%{text}",
        colorscale=colorscale, zmin=0, zmax=3,
        showscale=False,
        hovertemplate="Año: %{x}<br>Sector: %{y}<br>Fase: %{text}<extra></extra>",
    ))

    fig = base_layout(fig, "Fase Dominante por Sector y Año", height=240)
    fig.update_layout(margin=dict(l=80, r=20, t=50, b=30))
    fig.update_xaxes(title="", dtick=2)
    fig.update_yaxes(title="")
    return fig


def save_chart(fig: go.Figure, output_path, width: int = 1200, height: int = 700) -> None:
    """Save a Plotly figure as PNG or HTML."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == ".html":
        fig.write_html(str(output_path), full_html=True, include_plotlyjs="cdn")
    else:
        fig.write_image(str(output_path), width=width, height=height, scale=2)
