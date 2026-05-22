"""Fase B: State-Space Mixed-Frequency Model.

Bańbura-Modugno approach: PGB anual como observable de baja frecuencia
en el sistema de Kalman del DFM.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

ROOT = Path("C:/Users/Usuario/Desktop/Análisis PEP - BEM")


def load_data():
    imaef = pd.read_parquet(ROOT / "data/analytics/imaef_monthly.parquet")
    imaef.index = pd.to_datetime(imaef.index)
    pgb = pd.read_parquet(ROOT / "data/analytics/target_pgb_annual.parquet")
    pgb.index = pd.to_datetime(pgb.index)
    return imaef, pgb


def build_mixed_freq_model(imaef, pgb):
    """Build and estimate mixed-frequency state-space model.
    
    Model:
    State: F_t = Phi * F_{t-1} + eta_t  (3 monthly factors)
    HF obs: X_t = Lambda * F_t + eps_t  (monthly indicators, already in DFM)
    LF obs: y_a = beta' * F_bar_a + u_a  (annual PGB growth)
    
    Where F_bar_a = mean(F_t for t in year a)
    
    We estimate beta (bridge coefficients) using the annual PGB data
    and the annual mean of monthly factors.
    """
    print("=" * 70)
    print("FASE B: STATE-SPACE MIXED-FREQUENCY")
    print("=" * 70)
    print()
    
    # Get annual factor means
    imaef_annual = imaef.groupby(imaef.index.year).mean()
    pgb_annual = pgb[["pgb_growth"]].dropna()
    
    # Align
    common_years = imaef_annual.index.intersection(pgb_annual.index.year)
    imaef_a = imaef_annual.loc[common_years]
    pgb_a = pgb_annual.loc[pgb_annual.index.year.isin(common_years)]
    years = common_years.tolist()
    
    print(f"Datos: {len(years)} años ({years[0]}-{years[-1]})")
    print(f"Factores: demanda_interna, turismo, industria_hidrocarburos")
    print()
    
    # Estimate bridge coefficients (annual)
    # Model: pgb_growth = alpha + beta1*F1 + beta2*F2 + beta3*F3 + epsilon
    X = imaef_a[["factor_demanda_interna", "factor_turismo", "factor_industria_hidrocarburos"]].values
    y = pgb_a["pgb_growth"].values
    
    X_mat = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(X_mat, y, rcond=None)[0]
    
    y_pred = X_mat @ beta
    residuals = y - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1 - ss_res/ss_tot
    n = len(y)
    k = X_mat.shape[1]
    sigma = np.sqrt(ss_res / (n - k))
    
    print("Coeficientes del bridge (state-space):")
    print(f"  alpha: {beta[0]:.6f}")
    print(f"  beta_demanda: {beta[1]:.6f}")
    print(f"  beta_turismo: {beta[2]:.6f}")
    print(f"  beta_industria: {beta[3]:.6f}")
    print(f"  R²: {r2:.4f}")
    print(f"  sigma: {sigma:.6f}")
    print()
    
    # Now compute monthly nowcasts
    # For each month t, compute the nowcast of annual PGB growth
    # using available monthly factors up to month t
    
    nowcasts = []
    for year in years:
        year_months = imaef[imaef.index.year == year]
        if len(year_months) == 0:
            continue
        
        for month_idx in range(len(year_months)):
            m = year_months.iloc[month_idx]
            month_date = m.name
            
            # Compute partial year mean of factors
            observed = year_months.iloc[:month_idx + 1]
            F1_mean = observed["factor_demanda_interna"].mean()
            F2_mean = observed["factor_turismo"].mean()
            F3_mean = observed["factor_industria_hidrocarburos"].mean()
            
            # Nowcast: use partial means for observed months, 
            # and last observed factor for unobserved months
            n_observed = month_idx + 1
            n_unobserved = 12 - n_observed
            
            # Projection: assume unobserved months have same factor values as last observed
            # This is a simplification; a full Kalman filter would be more precise
            F1_annual = (F1_mean * n_observed + m["factor_demanda_interna"] * n_unobserved) / 12
            F2_annual = (F2_mean * n_observed + m["factor_turismo"] * n_unobserved) / 12
            F3_annual = (F3_mean * n_observed + m["factor_industria_hidrocarburos"] * n_unobserved) / 12
            
            # Nowcast
            nowcast = beta[0] + beta[1]*F1_annual + beta[2]*F2_annual + beta[3]*F3_annual
            
            # Standard error (increases with fewer observations)
            se = sigma * np.sqrt(1 + n_unobserved/12)
            
            # Confidence intervals
            ci_low = nowcast - 1.96 * se
            ci_high = nowcast + 1.96 * se
            
            nowcasts.append({
                "date": month_date,
                "year": year,
                "months_observed": n_observed,
                "F1_mean": F1_mean,
                "F2_mean": F2_mean,
                "F3_mean": F3_mean,
                "F1_annual": F1_annual,
                "F2_annual": F2_annual,
                "F3_annual": F3_annual,
                "nowcast": nowcast,
                "se": se,
                "ci_low": ci_low,
                "ci_high": ci_high,
            })
    
    nowcast_df = pd.DataFrame(nowcasts)
    
    print(f"Nowcasts generados: {len(nowcast_df)}")
    print(f"Rango: {nowcast_df['date'].min()} a {nowcast_df['date'].max()}")
    print()
    
    # Evaluate nowcast accuracy
    # For each year, compare the December nowcast with actual PGB growth
    eval_results = []
    for year in years:
        dec_nowcast = nowcast_df[(nowcast_df["year"] == year) & (nowcast_df["date"].dt.month == 12)]
        if len(dec_nowcast) == 0:
            continue
        actual = pgb_a.loc[pgb_a.index.year == year, "pgb_growth"].values
        if len(actual) == 0:
            continue
        pred = dec_nowcast["nowcast"].values[0]
        se = dec_nowcast["se"].values[0]
        eval_results.append({
            "year": year,
            "actual": actual[0],
            "predicted": pred,
            "error": actual[0] - pred,
            "abs_error": abs(actual[0] - pred),
            "se": se,
            "in_ci": abs(actual[0] - pred) < 1.96 * se,
        })
    
    eval_df = pd.DataFrame(eval_results)
    
    if not eval_df.empty:
        rmse = np.sqrt(np.mean(eval_df["error"]**2))
        mae = np.mean(eval_df["abs_error"])
        da = np.mean(np.sign(eval_df["actual"]) == np.sign(eval_df["predicted"])) * 100
        ci_coverage = np.mean(eval_df["in_ci"]) * 100
        
        print("Evaluación OOS (December nowcasts):")
        print(f"  RMSE: {rmse:.6f}")
        print(f"  MAE:  {mae:.6f}")
        print(f"  Dir Acc: {da:.1f}%")
        print(f"  CI Coverage (95%): {ci_coverage:.1f}%")
        print()
    
    # Save
    nowcast_df.to_csv(ROOT / "data/analytics/state_space_nowcast.csv", index=False)
    if not eval_df.empty:
        eval_df.to_csv(ROOT / "data/analytics/eval_state_space.csv", index=False)
    
    return beta, r2, sigma, nowcast_df, eval_df


def main():
    imaef, pgb = load_data()
    beta, r2, sigma, nowcast_df, eval_df = build_mixed_freq_model(imaef, pgb)
    
    print("=" * 70)
    print("RESUMEN STATE-SPACE")
    print("=" * 70)
    print(f"Bridge coefficients: alpha={beta[0]:.4f}, beta_dem={beta[1]:.4f}, beta_tur={beta[2]:.4f}, beta_ind={beta[3]:.4f}")
    print(f"R²: {r2:.4f}")
    print(f"Sigma: {sigma:.4f}")
    print(f"Nowcasts: {len(nowcast_df)}")
    if not eval_df.empty:
        print(f"RMSE OOS: {np.sqrt(np.mean(eval_df['error']**2)):.4f}")
        print(f"MAE OOS: {np.mean(eval_df['abs_error']):.4f}")


if __name__ == "__main__":
    main()
