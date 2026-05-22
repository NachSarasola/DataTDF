"""Análisis empírico del efecto derrame del turismo sobre la demanda interna en TDF.

Objetivo: cuantificar correlación y causalidad entre el factor turismo y las
series del bloque demanda interna, y derivar pesos ajustados para el IMAEF
exclusivamente de los datos.

Outputs:
    data/analytics/tourism_correlations.csv
    data/analytics/tourism_granger.csv
    data/analytics/tourism_spillover_decomposition.csv
    data/analytics/tourism_spillover_summary.json
    data/analytics/tourism_spillover.csv

Referencias:
    Granger (1969), "Investigating Causal Relations by Econometric Models..."
    Bańbura & Modugno (2014), "Maximum Likelihood Estimation of Factor Models..."
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"

# Pesos IIBB originales (referencia, no se usan para ajustar)
IIBB_WEIGHTS = {
    "demanda_interna": 0.55,
    "industria_hidrocarburos": 0.37,
    "turismo": 0.08,
}

DEMANDA_INTERNA_SERIES = [
    "supermerc_ventas_total",
    "supermerc_almacen",
    "supermerc_carnes",
    "supermerc_limpieza_perfum",
    "supermerc_electronicos",
    "recaudacion_total",
    "iibb_convenio_multilateral",
    "salario_sector_comercio",
    "salario_sector_manufactura",
    "salario_sector_hoteles_rest",
    "salario_sector_minas",
    "salario_sector_pesca",
    "elec_uso_general",
    "gas_usuarios_residenciales",
    "gas_usuarios_comerciales",
]


def _align_monthly_indices(factors: pd.DataFrame, indicators: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Align factor and indicator indices to common monthly frequency.

    Factors use month-end dates (2004-01-31), indicators use month-start (2004-01-01).
    This function converts both to a common PeriodIndex for alignment.
    """
    tourism_factor = factors.get("factor_turismo")
    if tourism_factor is None:
        return pd.Series(dtype=float), indicators

    # Convert both to monthly period index
    factor_period = tourism_factor.copy()
    factor_period.index = pd.PeriodIndex(tourism_factor.index, freq="M")

    ind_aligned = indicators.copy()
    ind_aligned.index = pd.PeriodIndex(indicators.index, freq="M")

    # Reindex factor to match indicator index
    common_idx = ind_aligned.index
    factor_aligned = factor_period.reindex(common_idx)

    return factor_aligned, ind_aligned


def compute_tourism_commerce_correlations(
    factors: pd.DataFrame,
    indicators: pd.DataFrame,
    max_lag: int = 6,
) -> pd.DataFrame:
    """Correlación Pearson entre factor turismo y series de demanda interna."""
    tourism_factor, indicators = _align_monthly_indices(factors, indicators)
    if tourism_factor.empty:
        logger.error("factor_turismo not found or alignment failed")
        return pd.DataFrame()

    rows = []
    for series_name in DEMANDA_INTERNA_SERIES:
        if series_name not in indicators.columns:
            continue
        serie = indicators[series_name]
        for lag in range(max_lag + 1):
            tourism_lagged = tourism_factor.shift(lag)
            aligned = pd.concat([serie, tourism_lagged], axis=1, sort=False).dropna()
            if len(aligned) < 30:
                continue
            corr, pvalue = stats.pearsonr(aligned.iloc[:, 0], aligned.iloc[:, 1])
            rows.append({
                "series": series_name,
                "lag_months": lag,
                "correlation": corr,
                "p_value": pvalue,
                "n_obs": len(aligned),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    idx_max = df.groupby("series")["correlation"].apply(
        lambda x: x.abs().idxmax()
    )
    optimal_lags = df.loc[idx_max, ["series", "lag_months", "correlation", "p_value"]].copy()
    optimal_lags.columns = ["series", "optimal_lag", "max_correlation", "max_corr_pvalue"]

    df = df.merge(optimal_lags, on="series")
    logger.info(f"Tourism-commerce correlations: {len(df)} rows, {df['series'].nunique()} series")
    return df


def run_granger_causality_tourism(
    factors: pd.DataFrame,
    indicators: pd.DataFrame,
    max_lag: int = 6,
) -> pd.DataFrame:
    """Test de Granger: ¿el factor turismo Granger-causa series de demanda interna?"""
    tourism_factor, indicators = _align_monthly_indices(factors, indicators)
    if tourism_factor.empty:
        logger.error("factor_turismo not found or alignment failed")
        return pd.DataFrame()

    rows = []
    for series_name in DEMANDA_INTERNA_SERIES:
        if series_name not in indicators.columns:
            continue
        serie = indicators[series_name]
        pair = pd.DataFrame({
            "target": serie,
            "tourism": tourism_factor,
        }).dropna()
        if len(pair) < max_lag * 6:
            continue
        try:
            result = grangercausalitytests(
                pair[["target", "tourism"]],
                maxlag=max_lag,
                verbose=False,
            )
            for lag in range(1, max_lag + 1):
                if lag not in result:
                    continue
                test_results = result[lag][0]
                f_stat = test_results["ssr_ftest"][0]
                p_value = test_results["ssr_ftest"][1]
                rows.append({
                    "target_series": series_name,
                    "predictor": "factor_turismo",
                    "lag": lag,
                    "f_statistic": f_stat,
                    "p_value": p_value,
                    "significant_5pct": p_value < 0.05,
                    "n_obs": len(pair),
                })
        except Exception as e:
            logger.warning(f"Granger test failed for {series_name}: {e}")
            continue

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    best = (
        df.groupby("target_series")["p_value"]
        .min()
        .reset_index(name="best_pvalue")
    )
    df = df.merge(best, on="target_series")
    logger.info(f"Granger causality tests: {len(df)} rows, {df['target_series'].nunique()} series")
    return df


def compute_spillover_decomposition(
    factors: pd.DataFrame,
    indicators: pd.DataFrame,
) -> pd.DataFrame:
    """Descomponer varianza de series de demanda interna en componente turismo.

    Regresión OLS: y = α + β·factor_turismo + ε
    R² mide la proporción de varianza de la serie explicada por el turismo.
    """
    tourism_factor, indicators = _align_monthly_indices(factors, indicators)
    if tourism_factor.empty:
        logger.error("factor_turismo not found or alignment failed")
        return pd.DataFrame()

    rows = []
    for series_name in DEMANDA_INTERNA_SERIES:
        if series_name not in indicators.columns:
            continue
        serie = indicators[series_name]
        aligned = pd.DataFrame({
            "y": serie,
            "tourism": tourism_factor,
        }).dropna()
        if len(aligned) < 30:
            continue
        X = aligned["tourism"]
        y = aligned["y"]
        cov_xy = X.cov(y)
        var_x = X.var()
        if var_x == 0:
            continue
        beta = cov_xy / var_x
        alpha = y.mean() - beta * X.mean()
        y_pred = alpha + beta * X
        ss_res = ((y - y_pred) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        n = len(aligned)
        se_beta = np.sqrt(ss_res / (n - 2)) / np.sqrt((n - 1) * var_x) if n > 2 else np.nan
        t_stat = beta / se_beta if se_beta and se_beta > 0 else np.nan
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 2)) if n > 2 else np.nan

        rows.append({
            "series": series_name,
            "alpha": alpha,
            "beta_tourism": beta,
            "se_beta": se_beta,
            "t_statistic": t_stat,
            "p_value": p_value,
            "r_squared": r_squared,
            "variance_explained_pct": r_squared * 100,
            "n_obs": n,
        })

    df = pd.DataFrame(rows)
    logger.info(f"Spillover decomposition: {len(df)} series analyzed")
    return df


def estimate_tourism_adjusted_weights(
    spillover_decomposition: pd.DataFrame,
    granger_results: pd.DataFrame,
    original_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Derivar pesos ajustados del turismo a partir del R² empírico.

    Metodología:
    1. Filtrar series de demanda interna con Granger significativo (p < 0.05).
    2. Calcular R² promedio ponderado por |β| de esas series.
    3. peso_indirecto = R²_promedio × peso_demanda_interna
    4. turismo_ajustado = turismo_directo + peso_indirecto
    5. demanda_ajustada = demanda_original - peso_indirecto
    6. Renormalizar.

    Si no hay series significativas, se mantienen los pesos IIBB originales.
    """
    weights = original_weights or IIBB_WEIGHTS.copy()

    if spillover_decomposition.empty or granger_results.empty:
        logger.info("No spillover or Granger results available, keeping original weights")
        return weights.copy()

    # Series con Granger significativo
    significant_series = set(
        granger_results[granger_results["significant_5pct"]]["target_series"].unique()
    )
    if not significant_series:
        logger.info("No Granger-significant series found, keeping original weights")
        return weights.copy()

    # Filtrar descomposición a series significativas
    decomp_sig = spillover_decomposition[
        spillover_decomposition["series"].isin(significant_series)
    ].copy()

    if decomp_sig.empty:
        logger.info("No decomposition data for significant series, keeping original weights")
        return weights.copy()

    # R² promedio ponderado por |β|
    decomp_sig["abs_beta"] = decomp_sig["beta_tourism"].abs()
    total_abs_beta = decomp_sig["abs_beta"].sum()
    if total_abs_beta == 0:
        logger.info("All betas are zero, keeping original weights")
        return weights.copy()

    weights_norm = decomp_sig["abs_beta"] / total_abs_beta
    r_squared_weighted = (decomp_sig["r_squared"] * weights_norm).sum()

    # Peso indirecto del turismo
    demanda_weight = weights["demanda_interna"]
    indirect_weight = r_squared_weighted * demanda_weight

    # Pesos ajustados
    adjusted = {
        "turismo": weights["turismo"] + indirect_weight,
        "demanda_interna": demanda_weight - indirect_weight,
        "industria_hidrocarburos": weights["industria_hidrocarburos"],
    }

    # Renormalizar
    total = sum(adjusted.values())
    if total > 0:
        adjusted = {k: v / total for k, v in adjusted.items()}

    logger.info(
        f"Adjusted weights (empirical): {adjusted} "
        f"(R²_weighted={r_squared_weighted:.4f}, indirect_weight={indirect_weight:.4f}, "
        f"significant_series={len(significant_series)})"
    )
    return adjusted


def run() -> None:
    """Ejecutar análisis completo de spillover turismo → demanda interna."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    factors_path = ANALYTICS / "imaef_monthly.parquet"
    indicators_path = ANALYTICS / "indicators_m.parquet"

    if not factors_path.exists() or not indicators_path.exists():
        logger.error("Required data files not found. Run DFM pipeline first.")
        return

    factors = pd.read_parquet(factors_path)
    indicators = pd.read_parquet(indicators_path)

    # 1. Correlaciones con rezagos
    logger.info("Computing tourism-commerce correlations...")
    corr_df = compute_tourism_commerce_correlations(factors, indicators)
    corr_df.to_csv(ANALYTICS / "tourism_correlations.csv", index=False)

    # 2. Tests de Granger
    logger.info("Running Granger causality tests...")
    granger_df = run_granger_causality_tourism(factors, indicators)
    granger_df.to_csv(ANALYTICS / "tourism_granger.csv", index=False)

    # 3. Descomposición de varianza
    logger.info("Computing spillover decomposition...")
    decomp_df = compute_spillover_decomposition(factors, indicators)
    decomp_df.to_csv(ANALYTICS / "tourism_spillover_decomposition.csv", index=False)

    # 4. Pesos ajustados (empíricos)
    adjusted_weights = estimate_tourism_adjusted_weights(decomp_df, granger_df)

    # 5. Resumen integrado
    significant_series = (
        granger_df[granger_df["significant_5pct"]]["target_series"].unique().tolist()
        if not granger_df.empty else []
    )

    summary = {
        "adjusted_weights": adjusted_weights,
        "original_weights": IIBB_WEIGHTS,
        "significant_granger_series": significant_series,
        "n_significant_series": len(significant_series),
        "max_correlation_series": (
            corr_df.assign(corr_abs=corr_df["correlation"].abs())
            .loc[corr_df.assign(corr_abs=corr_df["correlation"].abs()).groupby("series")["corr_abs"].idxmax()]
            .sort_values("correlation", key=lambda x: x.abs(), ascending=False)
            .head(5)[["series", "correlation", "optimal_lag"]]
            .to_dict(orient="records")
            if not corr_df.empty else []
        ),
        "variance_explained": (
            decomp_df.sort_values("r_squared", ascending=False)
            .head(5)[["series", "r_squared", "beta_tourism", "p_value"]]
            .to_dict(orient="records")
            if not decomp_df.empty else []
        ),
    }

    summary_path = ANALYTICS / "tourism_spillover_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # 6. Output consolidado
    output_rows = []
    if not decomp_df.empty:
        for _, row in decomp_df.iterrows():
            output_rows.append({
                "analysis": "spillover_decomposition",
                "series": row["series"],
                "beta_tourism": row["beta_tourism"],
                "r_squared": row["r_squared"],
                "p_value": row["p_value"],
                "variance_explained_pct": row["variance_explained_pct"],
            })
    if not granger_df.empty:
        best_granger = (
            granger_df.loc[granger_df.groupby("target_series")["p_value"].idxmin()]
            if not granger_df.empty else pd.DataFrame()
        )
        for _, row in best_granger.iterrows():
            output_rows.append({
                "analysis": "granger_causality",
                "series": row["target_series"],
                "beta_tourism": np.nan,
                "r_squared": np.nan,
                "p_value": row["best_pvalue"],
                "variance_explained_pct": np.nan,
                "granger_significant": row["significant_5pct"],
            })

    output_df = pd.DataFrame(output_rows)
    output_df.to_csv(ANALYTICS / "tourism_spillover.csv", index=False)

    logger.info(f"Saved tourism spillover analysis to {ANALYTICS}")
    logger.info(f"Adjusted weights: {adjusted_weights}")
    logger.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    run()
