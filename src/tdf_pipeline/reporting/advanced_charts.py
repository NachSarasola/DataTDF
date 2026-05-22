"""Advanced Plotly chart generators for TDF Economic Pipeline.

Fan charts, gauges, calendar heatmaps, distribution plots, Sankey,
rolling correlations, divergence charts, and macro annotations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from tdf_pipeline.reporting.design_system import (
    COLORS, FACTOR_COLORS, TEMPLATE, MACRO_EVENTS, base_layout, hex_to_rgba,
)


def create_fan_chart(nowcast: pd.DataFrame, n_periods: int = 16) -> go.Figure:
    """Fan chart with confidence bands (50%, 70%, 90%). Standard in central banks."""
    df = nowcast.tail(n_periods).copy()
    df["date"] = pd.PeriodIndex(df["target_quarter"], freq="Q").to_timestamp()

    fig = go.Figure()

    # Fan bands from widest to narrowest
    for fill_color, name in [
        ("rgba(44, 95, 138, 0.08)", "IC 90%"),
        ("rgba(44, 95, 138, 0.15)", "IC 70%"),
        ("rgba(44, 95, 138, 0.25)", "IC 50%"),
    ]:
        if "ci_low" in df.columns and "ci_high" in df.columns:
            fig.add_trace(go.Scatter(
                x=list(df["date"]) + list(df["date"][::-1]),
                y=list(df["ci_high"] * 100) + list((df["ci_low"] * 100)[::-1]),
                fill="toself", fillcolor=fill_color,
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip", showlegend=True, name=name,
            ))

    # Nowcast line
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["nowcast"] * 100,
        mode="lines+markers", line=dict(color=COLORS["primary"], width=2.5),
        marker=dict(size=6), name="Nowcast",
        hovertemplate="%{x|%Y-Q%q}<br>Nowcast: %{y:.1f}%<extra></extra>",
    ))

    # Actual values
    has_actual = df["pgb_growth_actual"].notna()
    if has_actual.any():
        a = df[has_actual]
        fig.add_trace(go.Scatter(
            x=a["date"], y=a["pgb_growth_actual"] * 100,
            mode="lines+markers", line=dict(color=COLORS["primary_dark"], width=2),
            marker=dict(size=8, symbol="diamond"), name="Observado",
            hovertemplate="%{x|%Y-Q%q}<br>Observado: %{y:.1f}%<extra></extra>",
        ))

    fig = base_layout(fig, "Nowcast VAB — Fan Chart con Intervalos de Confianza", height=450)
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5)
    fig.update_yaxes(title="Variación t.a.t. (%)")
    return fig


def create_gauge_chart(current_value: float, historical_values: pd.Series, label: str = "IMAEF") -> go.Figure:
    """Gauge showing current position in historical distribution.

    Zones: Recesión (<p25), Normal (p25-p75), Expansión (>p75).
    """
    p25, p50, p75 = float(historical_values.quantile(0.25)), float(historical_values.quantile(0.50)), float(historical_values.quantile(0.75))

    if current_value < p25:
        zone, zone_color = "Recesión", COLORS["negative"]
    elif current_value > p75:
        zone, zone_color = "Expansión", COLORS["positive"]
    else:
        zone, zone_color = "Normal", COLORS["secondary"]

    data_min, data_max = float(historical_values.min()), float(historical_values.max())
    data_range = data_max - data_min if data_max != data_min else 1.0

    def normalize(v):
        return max(0, min(100, (v - data_min) / data_range * 100))

    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=normalize(current_value),
        title={"text": f"{label}<br><span style='font-size:0.8em;color:#666'>{zone}</span>"},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#333"},
            "bar": {"color": zone_color}, "bgcolor": "white",
            "borderwidth": 2, "bordercolor": "#ccc",
            "steps": [
                {"range": [0, normalize(p25)], "color": "#fdedec"},
                {"range": [normalize(p25), normalize(p75)], "color": "#fef5e7"},
                {"range": [normalize(p75), 100], "color": "#e8f8ef"},
            ],
            "threshold": {"line": {"color": zone_color, "width": 4}, "thickness": 0.75, "value": normalize(current_value)},
        },
    ))

    fig.update_layout(
        height=300,
        annotations=[
            dict(text=f"Valor: {current_value:.1f}", x=0.5, y=0.15, xref="paper", yref="paper", showarrow=False, font=dict(size=14, color="#333")),
            dict(text=f"P25: {p25:.1f} | P50: {p50:.1f} | P75: {p75:.1f}", x=0.5, y=0.05, xref="paper", yref="paper", showarrow=False, font=dict(size=11, color="#666")),
        ],
    )
    return fig


def create_calendar_heatmap(series: pd.Series, title: str = "Mapa de Calor — Actividad Económica") -> go.Figure:
    """Calendar heatmap: rows=years, cols=months. Green=growth, Red=contraction."""
    df = series.to_frame().copy()
    df.index = pd.to_datetime(df.index)
    df["year"], df["month"] = df.index.year, df.index.month
    df = df.pivot_table(index="year", columns="month", values=df.columns[0])

    fig = go.Figure(go.Heatmap(
        z=df.values,
        x=["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"],
        y=[str(int(y)) for y in df.index],
        colorscale="RdYlGn", zmid=0,
        text=np.round(df.values, 1), texttemplate="%{text}", textfont=dict(size=10),
        hovertemplate="Año: %{y}<br>Mes: %{x}<br>Valor: %{z:.1f}<extra></extra>",
        colorbar=dict(title="Valor", thickness=15),
    ))
    fig = base_layout(fig, title, height=max(300, len(df) * 30))
    fig.update_xaxes(side="top")
    return fig


def create_distribution_chart(series: pd.Series, current_value: float | None = None, title: str = "Distribución Histórica") -> go.Figure:
    """Histogram + KDE overlay with current position marker."""
    from scipy import stats as scipy_stats

    values = series.dropna().values
    if len(values) < 10:
        fig = go.Figure()
        fig.add_annotation(text="Datos insuficientes", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
        return fig

    kde = scipy_stats.gaussian_kde(values)
    x_range = np.linspace(values.min() - values.std(), values.max() + values.std(), 200)
    y_kde = kde(x_range)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=values, nbinsx=40, histnorm="probability density",
        marker_color="rgba(44, 95, 138, 0.4)", marker_line_color=COLORS["primary"], marker_line_width=1,
        name="Distribución", hovertemplate="Valor: %{x:.2f}<br>Densidad: %{y:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x_range, y=y_kde, mode="lines", line=dict(color=COLORS["primary"], width=2.5),
        name="KDE", hovertemplate="Valor: %{x:.2f}<br>Densidad: %{y:.4f}<extra></extra>",
    ))

    if current_value is not None:
        fig.add_vline(x=current_value, line_dash="dash", line_color=COLORS["negative"], line_width=2,
                      annotation_text=f"Actual: {current_value:.1f}")
        pct = float(scipy_stats.percentileofscore(values, current_value))
        shade = "rgba(231, 76, 60, 0.15)" if pct < 25 else "rgba(39, 174, 96, 0.15)" if pct > 75 else "rgba(243, 156, 18, 0.15)"
        fig.add_vrect(x0=values.min(), x1=current_value, fillcolor=shade, line_width=0)
        fig.add_annotation(text=f"Percentil: {pct:.0f}%", x=current_value, y=max(y_kde) * 0.9,
                          showarrow=True, arrowhead=2, arrowsize=1, font=dict(size=12, color=COLORS["primary"]))

    fig = base_layout(fig, title, height=400)
    fig.update_xaxes(title="Valor")
    fig.update_yaxes(title="Densidad")
    return fig


def add_macro_annotations(fig: go.Figure, events: dict[str, str] | None = None, row: int | None = None, col: int | None = None) -> go.Figure:
    """Add vertical lines + labels for macro events."""
    if events is None:
        events = MACRO_EVENTS
    kwargs = {}
    if row is not None: kwargs["row"] = row
    if col is not None: kwargs["col"] = col

    for date_str, label in events.items():
        fig.add_vline(x=date_str, line_dash="dot", line_color="rgba(231, 76, 60, 0.3)", line_width=1,
                      annotation_text=label, annotation_position="top left",
                      annotation_font=dict(size=9, color="#999"), **kwargs)
    return fig


def create_divergence_chart(imaef_nowcast: pd.Series, vab_actual: pd.Series, title: str = "Brecha IMAEF vs VAB Observado") -> go.Figure:
    """Gap between projection and actual with ±2σ significance band."""
    df = pd.DataFrame({"imaef": imaef_nowcast, "vab": vab_actual}).dropna()
    if len(df) < 2:
        fig = go.Figure()
        fig.add_annotation(text="Datos insuficientes", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
        return fig

    df["divergence"] = df["imaef"] - df["vab"]
    std = df["divergence"].std()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["divergence"] * 100, mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2), marker=dict(size=5), name="Brecha",
        hovertemplate="%{x|%Y-Q%q}<br>Brecha: %{y:.2f}pp<extra></extra>",
    ))
    fig.add_hrect(y0=-2*std*100, y1=2*std*100, fillcolor="rgba(39, 174, 96, 0.1)", line_width=0)
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5)

    fig = base_layout(fig, title, height=400)
    fig.update_yaxes(title="Brecha (pp)")
    return fig


def create_rolling_correlation_heatmap(indicators: pd.DataFrame, window: int = 24, top_n: int = 8, title: str = "Correlaciones Rolling") -> go.Figure:
    """Rolling correlation heatmap over time for top indicator pairs."""
    top_cols = indicators.std().nlargest(top_n).index.tolist()
    sub = indicators[top_cols].dropna()
    if len(sub) < window:
        fig = go.Figure()
        fig.add_annotation(text=f"Datos insuficientes (necesita {window} obs)", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
        return fig

    pairs = []
    for i, c1 in enumerate(top_cols):
        for c2 in top_cols[i+1:]:
            pairs.append((f"{c1[:15]} vs {c2[:15]}", sub[c1].rolling(window).corr(sub[c2])))

    if not pairs:
        fig = go.Figure()
        fig.add_annotation(text="Sin pares disponibles", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
        return fig

    corr_matrix = pd.DataFrame({name: corr for name, corr in pairs}).dropna(how="all")
    fig = go.Figure(go.Heatmap(
        z=corr_matrix.values.T, x=corr_matrix.columns,
        y=[str(d.date())[:7] for d in corr_matrix.index],
        colorscale="RdBu_r", zmin=-1, zmax=1,
        text=np.round(corr_matrix.values.T, 2), texttemplate="%{text:.2f}", textfont=dict(size=8),
        hovertemplate="Par: %{x}<br>Período: %{y}<br>Corr: %{z:.3f}<extra></extra>",
        colorbar=dict(title="Corr", thickness=12),
    ))
    fig = base_layout(fig, title, height=max(400, len(corr_matrix) * 20))
    fig.update_xaxes(tickangle=-45, tickfont=dict(size=8))
    fig.update_yaxes(tickfont=dict(size=8))
    return fig


def create_sankey_diagram(indicators: dict[str, float], factors: dict[str, float], title: str = "Flujo: Indicadores → Factores → IMAEF") -> go.Figure:
    """Sankey showing indicator → factor → IMAEF flow."""
    labels, colors_list, source, target, value = [], [], [], [], []

    labels.append("IMAEF")
    colors_list.append(COLORS["primary"])

    for i, (fname, weight) in enumerate(factors.items()):
        labels.append(fname.replace("_", " ").title())
        colors_list.append(FACTOR_COLORS.get(f"factor_{fname}", COLORS["neutral"]))
        source.append(i)
        target.append(0)
        value.append(abs(weight))

    for i, (iname, loading) in enumerate(indicators.items()):
        labels.append(iname[:25])
        colors_list.append(COLORS["secondary"])
        for j, fname in enumerate(factors):
            if fname in iname.lower():
                source.append(len(factors) + i)
                target.append(j + 1)
                value.append(abs(loading))
                break

    fig = go.Figure(go.Sankey(
        node=dict(pad=15, thickness=20, line=dict(color="black", width=0.5), label=labels, color=colors_list),
        link=dict(source=source, target=target, value=value, color=["rgba(44, 95, 138, 0.3)"] * len(source)),
    ))
    return base_layout(fig, title, height=500)
