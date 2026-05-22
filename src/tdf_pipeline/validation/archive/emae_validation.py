"""Fase 2.2: Validación IMAEF vs EMAE nacional.

Correlaciones contemporáneas, rolling, lead-lag y Granger causality.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]


def load_imaef_emae():
    """Load IMAEF monthly and EMAE national series."""
    # IMAEF
    imaef_path = ROOT / "data" / "analytics" / "imaef_monthly.parquet"
    imaef = pd.read_parquet(imaef_path)
    # IMAEF index is end-of-month
    imaef.index = pd.to_datetime(imaef.index)
    
    # EMAE
    emae_path = ROOT / "data" / "manual" / "national_indicators.csv"
    emae_df = pd.read_csv(emae_path, comment="#")
    emae_df["date"] = pd.to_datetime(emae_df["date"])
    emae_df = emae_df.set_index("date")
    # EMAE index is start-of-month, convert to end-of-month for alignment
    emae_df.index = emae_df.index + pd.offsets.MonthEnd(0)
    
    # Align to same frequency (end-of-month)
    common = imaef.index.intersection(emae_df.index)
    if len(common) == 0:
        # Try merging by month
        imaef["month"] = imaef.index.to_period("M")
        emae_df["month"] = emae_df.index.to_period("M")
        merged = imaef.join(emae_df[["emae", "tcr"]], on="month", how="inner")
        merged = merged.set_index(imaef.index[:len(merged)])
        return merged, merged
    else:
        imaef_aligned = imaef.loc[common]
        emae_aligned = emae_df.loc[common]
        return imaef_aligned, emae_aligned


def compute_growth_rates(series, periods=1):
    """Compute period-over-period growth rates."""
    return series.pct_change(periods)


def contemporaneous_correlation(imaef, emae):
    """Compute correlation between IMAEF level growth and EMAE growth."""
    # Use IMAEF level (index) not factor (standardized)
    imaef_growth = compute_growth_rates(imaef["imaef_level"])
    emae_growth = compute_growth_rates(emae["emae"])
    
    # Drop NaN
    valid = pd.DataFrame({
        "imaef_growth": imaef_growth,
        "emae_growth": emae_growth,
    }).dropna()
    
    corr, p_value = stats.pearsonr(valid["imaef_growth"], valid["emae_growth"])
    corr_spearman, p_spearman = stats.spearmanr(valid["imaef_growth"], valid["emae_growth"])
    
    return {
        "pearson_corr": corr,
        "pearson_p": p_value,
        "spearman_corr": corr_spearman,
        "spearman_p": p_spearman,
        "n_obs": len(valid),
        "valid": corr > 0.5,
    }


def rolling_correlation(imaef, emae, window=36):
    """Compute rolling correlation with 36-month window."""
    imaef_growth = compute_growth_rates(imaef["imaef_level"])
    emae_growth = compute_growth_rates(emae["emae"])
    
    df = pd.DataFrame({
        "imaef_growth": imaef_growth,
        "emae_growth": emae_growth,
    }).dropna()
    
    rolling_corr = df["imaef_growth"].rolling(window).corr(df["emae_growth"])
    
    # Identify periods of high/low correlation
    high_corr = rolling_corr[rolling_corr > 0.6]
    low_corr = rolling_corr[rolling_corr < 0.3]
    
    results = {
        "rolling_corr": rolling_corr,
        "mean_corr": rolling_corr.mean(),
        "median_corr": rolling_corr.median(),
        "min_corr": rolling_corr.min(),
        "max_corr": rolling_corr.max(),
        "months_high_corr": len(high_corr),
        "months_low_corr": len(low_corr),
        "pct_high_corr": len(high_corr) / len(rolling_corr.dropna()) * 100,
        "pct_low_corr": len(low_corr) / len(rolling_corr.dropna()) * 100,
    }
    
    return results


def lead_lag_analysis(imaef, emae, max_lag=12):
    """Test if IMAEF leads or lags EMAE."""
    imaef_growth = compute_growth_rates(imaef["imaef_level"])
    emae_growth = compute_growth_rates(emae["emae"])
    
    df = pd.DataFrame({
        "imaef_growth": imaef_growth,
        "emae_growth": emae_growth,
    }).dropna()
    
    results = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            corr = df["imaef_growth"].corr(df["emae_growth"])
        elif lag > 0:
            # IMAEF leads EMAE by `lag` months
            corr = df["imaef_growth"].shift(lag).corr(df["emae_growth"])
        else:
            # EMAE leads IMAEF by `lag` months
            corr = df["imaef_growth"].corr(df["emae_growth"].shift(-lag))
        
        results[lag] = corr
    
    best_lag = max(results, key=results.get)
    best_corr = results[best_lag]
    
    interpretation = ""
    if best_lag > 0:
        interpretation = f"IMAEF leads EMAE by {best_lag} months (corr={best_corr:.3f})"
    elif best_lag < 0:
        interpretation = f"EMAE leads IMAEF by {abs(best_lag)} months (corr={best_corr:.3f})"
    else:
        interpretation = f"Contemporaneous correlation is highest (corr={best_corr:.3f})"
    
    return {
        "correlations": results,
        "best_lag": best_lag,
        "best_corr": best_corr,
        "interpretation": interpretation,
    }


def granger_causality_test(imaef, emae, max_lag=6):
    """Simple Granger causality test using OLS."""
    imaef_growth = compute_growth_rates(imaef["imaef_level"])
    emae_growth = compute_growth_rates(emae["emae"])
    
    df = pd.DataFrame({
        "imaef_growth": imaef_growth,
        "emae_growth": emae_growth,
    }).dropna()
    
    results = {}
    
    for lag in range(1, max_lag + 1):
        # Test 1: Does IMAEF Granger-cause EMAE?
        # EMAE_t = alpha + beta * EMAE_{t-1} + gamma * IMAEF_{t-1}
        y = df["emae_growth"].iloc[lag:]
        X_restricted = df["emae_growth"].shift(1).iloc[lag:]
        X_unrestricted = pd.DataFrame({
            "emae_lag": df["emae_growth"].shift(1).iloc[lag:],
            "imaef_lag": df["imaef_growth"].shift(1).iloc[lag:],
        })
        
        # Restricted model (only EMAE lags)
        X_r = pd.concat([pd.Series(1, index=X_restricted.index), X_restricted], axis=1)
        X_r.columns = ["const", "emae_lag"]
        beta_r = np.linalg.lstsq(X_r, y, rcond=None)[0]
        resid_r = y - X_r @ beta_r
        ssr_r = np.sum(resid_r**2)
        
        # Unrestricted model (EMAE + IMAEF lags)
        X_u = pd.concat([pd.Series(1, index=X_unrestricted.index), X_unrestricted], axis=1)
        X_u.columns = ["const", "emae_lag", "imaef_lag"]
        beta_u = np.linalg.lstsq(X_u, y, rcond=None)[0]
        resid_u = y - X_u @ beta_u
        ssr_u = np.sum(resid_u**2)
        
        # F-test
        n = len(y)
        k = 1  # number of restrictions
        df1 = k
        df2 = n - X_u.shape[1]
        f_stat = ((ssr_r - ssr_u) / df1) / (ssr_u / df2)
        
        # p-value from F distribution
        from scipy.stats import f
        p_value = 1 - f.cdf(f_stat, df1, df2)
        
        results[f"lag_{lag}"] = {
            "f_stat": f_stat,
            "p_value": p_value,
            "significant": p_value < 0.05,
        }
    
    # Test 2: Does EMAE Granger-cause IMAEF? (reverse)
    results_reverse = {}
    for lag in range(1, max_lag + 1):
        y = df["imaef_growth"].iloc[lag:]
        X_restricted = df["imaef_growth"].shift(1).iloc[lag:]
        X_unrestricted = pd.DataFrame({
            "imaef_lag": df["imaef_growth"].shift(1).iloc[lag:],
            "emae_lag": df["emae_growth"].shift(1).iloc[lag:],
        })
        
        X_r = pd.concat([pd.Series(1, index=X_restricted.index), X_restricted], axis=1)
        X_r.columns = ["const", "imaef_lag"]
        beta_r = np.linalg.lstsq(X_r, y, rcond=None)[0]
        resid_r = y - X_r @ beta_r
        ssr_r = np.sum(resid_r**2)
        
        X_u = pd.concat([pd.Series(1, index=X_unrestricted.index), X_unrestricted], axis=1)
        X_u.columns = ["const", "imaef_lag", "emae_lag"]
        beta_u = np.linalg.lstsq(X_u, y, rcond=None)[0]
        resid_u = y - X_u @ beta_u
        ssr_u = np.sum(resid_u**2)
        
        n = len(y)
        k = 1
        df1 = k
        df2 = n - X_u.shape[1]
        f_stat = ((ssr_r - ssr_u) / df1) / (ssr_u / df2)
        
        from scipy.stats import f
        p_value = 1 - f.cdf(f_stat, df1, df2)
        
        results_reverse[f"lag_{lag}"] = {
            "f_stat": f_stat,
            "p_value": p_value,
            "significant": p_value < 0.05,
        }
    
    # Summary
    imaef_causes_emae = any(r["significant"] for r in results.values())
    emae_causes_imaef = any(r["significant"] for r in results_reverse.values())
    
    if imaef_causes_emae and emae_causes_imaef:
        causality = "Bidirectional (ciclos integrados)"
    elif imaef_causes_emae:
        causality = "IMAEF -> EMAE (IMAEF es leading indicator)"
    elif emae_causes_imaef:
        causality = "EMAE -> IMAEF (IMAEF es rezagado)"
    else:
        causality = "No hay causalidad de Granger (ciclos desacoplados)"
    
    return {
        "imaef_causes_emae": results,
        "emae_causes_imaef": results_reverse,
        "imaef_causes_emae_any": imaef_causes_emae,
        "emae_causes_imaef_any": emae_causes_imaef,
        "causality_interpretation": causality,
    }


def main():
    print("=" * 70)
    print("FASE 2.2: Validación IMAEF vs EMAE Nacional")
    print("=" * 70)
    print()
    
    imaef, emae = load_imaef_emae()
    print(f"Sample: {imaef.index.min().date()} to {imaef.index.max().date()}")
    print(f"Observations: {len(imaef)}")
    print()
    
    # 2.2a: Contemporaneous correlation
    print("-" * 50)
    print("2.2a: Correlación Contemporánea")
    print("-" * 50)
    corr_results = contemporaneous_correlation(imaef, emae)
    print(f"Pearson corr: {corr_results['pearson_corr']:.4f} (p={corr_results['pearson_p']:.4f})")
    print(f"Spearman corr: {corr_results['spearman_corr']:.4f} (p={corr_results['spearman_p']:.4f})")
    print(f"N obs: {corr_results['n_obs']}")
    print(f"Valid (corr > 0.5): {'YES' if corr_results['valid'] else 'NO'}")
    print()
    
    # 2.2b: Rolling correlation
    print("-" * 50)
    print("2.2b: Correlación Rolling (36 meses)")
    print("-" * 50)
    rolling_results = rolling_correlation(imaef, emae)
    print(f"Mean rolling corr: {rolling_results['mean_corr']:.4f}")
    print(f"Median rolling corr: {rolling_results['median_corr']:.4f}")
    print(f"Min: {rolling_results['min_corr']:.4f}, Max: {rolling_results['max_corr']:.4f}")
    print(f"% tiempo alta corr (>0.6): {rolling_results['pct_high_corr']:.1f}%")
    print(f"% tiempo baja corr (<0.3): {rolling_results['pct_low_corr']:.1f}%")
    print()
    
    # 2.2c: Lead-lag
    print("-" * 50)
    print("2.2c: Lead-Lag Analysis")
    print("-" * 50)
    lead_lag = lead_lag_analysis(imaef, emae)
    print(f"Best lag: {lead_lag['best_lag']} months")
    print(f"Best corr: {lead_lag['best_corr']:.4f}")
    print(f"Interpretation: {lead_lag['interpretation']}")
    print()
    
    # 2.2d: Granger causality
    print("-" * 50)
    print("2.2d: Granger Causality")
    print("-" * 50)
    granger = granger_causality_test(imaef, emae)
    print(f"IMAEF -> EMAE: {'Significant' if granger['imaef_causes_emae_any'] else 'Not significant'}")
    print(f"EMAE -> IMAEF: {'Significant' if granger['emae_causes_imaef_any'] else 'Not significant'}")
    print(f"Causality: {granger['causality_interpretation']}")
    print()
    
    # Save results
    output_path = ROOT / "data" / "analytics" / "emae_validation.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    results_df = pd.DataFrame({
        "metric": [
            "pearson_corr",
            "pearson_p",
            "spearman_corr",
            "spearman_p",
            "n_obs",
            "valid_corr_gt_0.5",
            "rolling_mean_corr",
            "rolling_median_corr",
            "rolling_min_corr",
            "rolling_max_corr",
            "pct_high_corr",
            "pct_low_corr",
            "best_lag_months",
            "best_lag_corr",
            "imaef_causes_emae",
            "emae_causes_imaef",
        ],
        "value": [
            corr_results["pearson_corr"],
            corr_results["pearson_p"],
            corr_results["spearman_corr"],
            corr_results["spearman_p"],
            corr_results["n_obs"],
            int(corr_results["valid"]),
            rolling_results["mean_corr"],
            rolling_results["median_corr"],
            rolling_results["min_corr"],
            rolling_results["max_corr"],
            rolling_results["pct_high_corr"],
            rolling_results["pct_low_corr"],
            lead_lag["best_lag"],
            lead_lag["best_corr"],
            int(granger["imaef_causes_emae_any"]),
            int(granger["emae_causes_imaef_any"]),
        ],
    })
    
    results_df.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")
    
    # Summary
    print()
    print("=" * 70)
    print("RESUMEN DE VALIDACIÓN")
    print("=" * 70)
    
    if corr_results["valid"]:
        print("IMAEF mide ciclo real: SÍ (corr > 0.5)")
    else:
        print("IMAEF mide ciclo real: PARCIAL (corr < 0.5)")
    
    if lead_lag["best_lag"] > 0:
        print(f"IMAEF es leading indicator: SÍ (lidera por {lead_lag['best_lag']} meses)")
    else:
        print("IMAEF es leading indicator: NO")
    
    if granger["imaef_causes_emae_any"]:
        print("Causalidad Granger: IMAEF -> EMAE confirmada")
    else:
        print("Causalidad Granger: No confirmada")
    
    print()
    print("Recomendación: " + ("EMAE es útil como target auxiliar" if corr_results["valid"] else "EMAE tiene utilidad limitada; considerar state-space"))


if __name__ == "__main__":
    main()
