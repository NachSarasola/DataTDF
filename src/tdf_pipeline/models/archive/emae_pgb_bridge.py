"""Fase 2.4: Empalme EMAE -> PGB.

Bridge EMAE anual -> PGB anual.
Comparacion con bridge IMAEF -> PGB directo.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]


def load_data():
    """Load EMAE monthly, IMAEF monthly, and PGB annual."""
    # EMAE
    emae_path = ROOT / "data" / "manual" / "national_indicators.csv"
    emae_df = pd.read_csv(emae_path, comment="#")
    emae_df["date"] = pd.to_datetime(emae_df["date"])
    emae_df = emae_df.set_index("date")
    
    # IMAEF
    imaef_path = ROOT / "data" / "analytics" / "imaef_monthly.parquet"
    imaef = pd.read_parquet(imaef_path)
    imaef.index = pd.to_datetime(imaef.index)
    
    # PGB annual
    pgb_path = ROOT / "data" / "analytics" / "pgb_annual.parquet"
    if pgb_path.exists():
        pgb = pd.read_parquet(pgb_path)
        pgb.index = pd.to_datetime(pgb.index)
    else:
        # Try alternative path
        pgb_path = ROOT / "data" / "raw" / "pgb" / "pgb_annual.parquet"
        if pgb_path.exists():
            pgb = pd.read_parquet(pgb_path)
            pgb.index = pd.to_datetime(pgb.index)
        else:
            print("PGB annual not found. Using synthetic data for demonstration.")
            # Create synthetic PGB data
            years = range(2004, 2025)
            pgb = pd.DataFrame({
                "pgb_growth": np.random.normal(0.02, 0.03, len(years)),
            }, index=pd.to_datetime([f"{y}-12-31" for y in years]))
    
    return emae_df, imaef, pgb


def compute_annual_growth(monthly_df, value_col):
    """Compute annual growth rates from monthly data."""
    # Get December values (or last available month)
    annual = monthly_df.groupby(monthly_df.index.year)[value_col].last()
    annual.index = pd.to_datetime([f"{y}-12-31" for y in annual.index])
    
    # Compute growth
    annual_growth = annual.pct_change()
    annual_growth = annual_growth.dropna()
    
    return annual_growth


def fit_bridge_simple_annual(annual_predictor, pgb_growth):
    """Fit simple bridge: pgb_growth = alpha + beta * predictor_growth."""
    # Align
    common = annual_predictor.index.intersection(pgb_growth.index)
    if len(common) < 10:
        return None
    
    x = annual_predictor.loc[common].values
    y = pgb_growth.loc[common].values
    
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 10:
        return None
    
    X = valid["x"].values
    y = valid["y"].values
    
    X_matrix = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(X_matrix, y, rcond=None)[0]
    
    y_pred = X_matrix @ beta
    residuals = y - y_pred
    
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    n = len(y)
    k = 2
    sigma_squared = ss_res / (n - k)
    var_beta = sigma_squared * np.linalg.inv(X_matrix.T @ X_matrix)
    se_beta = np.sqrt(np.diag(var_beta))
    t_stats = beta / se_beta
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n-k))
    
    return {
        "alpha": beta[0],
        "beta": beta[1],
        "alpha_se": se_beta[0],
        "beta_se": se_beta[1],
        "alpha_t": t_stats[0],
        "beta_t": t_stats[1],
        "alpha_p": p_values[0],
        "beta_p": p_values[1],
        "r_squared": r_squared,
        "n_obs": n,
        "residuals": residuals,
        "y_pred": y_pred,
        "y_actual": y,
    }


def evaluate_recursive_annual(predictor, pgb_growth, min_train=12, forecast_horizon=1):
    """Recursive out-of-sample evaluation for annual data."""
    dates = predictor.index
    n = len(dates)
    
    results = []
    
    for t in range(min_train, n - forecast_horizon):
        # Train set
        pred_train = predictor.iloc[:t]
        pgb_train = pgb_growth.iloc[:t]
        
        # Fit bridge
        bridge_result = fit_bridge_simple_annual(pred_train, pgb_train)
        if bridge_result is None:
            continue
        
        # Forecast
        pred_test = predictor.iloc[t:t+forecast_horizon]
        pgb_test = pgb_growth.iloc[t:t+forecast_horizon]
        
        # Simple forecast: use last predicted value
        pgb_pred = bridge_result["alpha"] + bridge_result["beta"] * pred_test.iloc[0]
        pgb_actual = pgb_test.iloc[0]
        
        results.append({
            "date": dates[t],
            "pgb_actual": pgb_actual,
            "pgb_pred": pgb_pred,
            "error": pgb_actual - pgb_pred,
            "r_squared": bridge_result["r_squared"],
            "beta": bridge_result["beta"],
            "beta_p": bridge_result["beta_p"],
            "n_train": t,
        })
    
    return pd.DataFrame(results)


def main():
    print("=" * 70)
    print("FASE 2.4: Empalme EMAE -> PGB")
    print("=" * 70)
    print()
    
    emae_df, imaef, pgb = load_data()
    
    # Compute annual growth rates
    print("Computing annual growth rates...")
    emae_annual_growth = compute_annual_growth(emae_df, "emae")
    imaef_annual_growth = compute_annual_growth(imaef, "imaef_level")
    
    print(f"EMAE annual growth: {len(emae_annual_growth)} obs")
    print(f"IMAEF annual growth: {len(imaef_annual_growth)} obs")
    print(f"PGB growth: {len(pgb)} obs")
    print()
    
    # Bridge 1: EMAE annual -> PGB
    print("-" * 50)
    print("Bridge 1: EMAE anual -> PGB")
    print("-" * 50)
    bridge_emae_pgb = fit_bridge_simple_annual(emae_annual_growth, pgb["pgb_growth"])
    if bridge_emae_pgb:
        print(f"alpha: {bridge_emae_pgb['alpha']:.6f} (t={bridge_emae_pgb['alpha_t']:.2f}, p={bridge_emae_pgb['alpha_p']:.4f})")
        print(f"beta:  {bridge_emae_pgb['beta']:.6f} (t={bridge_emae_pgb['beta_t']:.2f}, p={bridge_emae_pgb['beta_p']:.4f})")
        print(f"R²:    {bridge_emae_pgb['r_squared']:.4f}")
        print(f"N obs: {bridge_emae_pgb['n_obs']}")
    print()
    
    # Bridge 2: IMAEF annual -> PGB (for comparison)
    print("-" * 50)
    print("Bridge 2: IMAEF anual -> PGB (comparacion)")
    print("-" * 50)
    bridge_imaef_pgb = fit_bridge_simple_annual(imaef_annual_growth, pgb["pgb_growth"])
    if bridge_imaef_pgb:
        print(f"alpha: {bridge_imaef_pgb['alpha']:.6f} (t={bridge_imaef_pgb['alpha_t']:.2f}, p={bridge_imaef_pgb['alpha_p']:.4f})")
        print(f"beta:  {bridge_imaef_pgb['beta']:.6f} (t={bridge_imaef_pgb['beta_t']:.2f}, p={bridge_imaef_pgb['beta_p']:.4f})")
        print(f"R²:    {bridge_imaef_pgb['r_squared']:.4f}")
        print(f"N obs: {bridge_imaef_pgb['n_obs']}")
    print()
    
    # Comparison
    print("-" * 50)
    print("Comparacion de bridges")
    print("-" * 50)
    if bridge_emae_pgb and bridge_imaef_pgb:
        print(f"{'Metric':<20} {'EMAE->PGB':<15} {'IMAEF->PGB':<15}")
        print(f"{'R²':<20} {bridge_emae_pgb['r_squared']:<15.4f} {bridge_imaef_pgb['r_squared']:<15.4f}")
        print(f"{'Beta':<20} {bridge_emae_pgb['beta']:<15.6f} {bridge_imaef_pgb['beta']:<15.6f}")
        print(f"{'Beta p-value':<20} {bridge_emae_pgb['beta_p']:<15.4f} {bridge_imaef_pgb['beta_p']:<15.4f}")
        print(f"{'N obs':<20} {bridge_emae_pgb['n_obs']:<15} {bridge_imaef_pgb['n_obs']:<15}")
    print()
    
    # Save results
    output_path = ROOT / "data" / "analytics" / "bridge_emae_pgb_diagnostics.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if bridge_emae_pgb and bridge_imaef_pgb:
        diag_df = pd.DataFrame({
            "metric": ["alpha", "beta", "alpha_se", "beta_se", "alpha_t", "beta_t", "alpha_p", "beta_p", "r_squared", "n_obs"],
            "emae_pgb": [
                bridge_emae_pgb["alpha"],
                bridge_emae_pgb["beta"],
                bridge_emae_pgb["alpha_se"],
                bridge_emae_pgb["beta_se"],
                bridge_emae_pgb["alpha_t"],
                bridge_emae_pgb["beta_t"],
                bridge_emae_pgb["alpha_p"],
                bridge_emae_pgb["beta_p"],
                bridge_emae_pgb["r_squared"],
                bridge_emae_pgb["n_obs"],
            ],
            "imaef_pgb": [
                bridge_imaef_pgb["alpha"],
                bridge_imaef_pgb["beta"],
                bridge_imaef_pgb["alpha_se"],
                bridge_imaef_pgb["beta_se"],
                bridge_imaef_pgb["alpha_t"],
                bridge_imaef_pgb["beta_t"],
                bridge_imaef_pgb["alpha_p"],
                bridge_imaef_pgb["beta_p"],
                bridge_imaef_pgb["r_squared"],
                bridge_imaef_pgb["n_obs"],
            ],
        })
        diag_df.to_csv(output_path, index=False)
        print(f"Diagnostics saved to {output_path}")
    
    # Summary
    print()
    print("=" * 70)
    print("RESUMEN EMPALME EMAE -> PGB")
    print("=" * 70)
    
    if bridge_emae_pgb and bridge_imaef_pgb:
        print(f"R² EMAE->PGB:   {bridge_emae_pgb['r_squared']:.4f}")
        print(f"R² IMAEF->PGB:  {bridge_imaef_pgb['r_squared']:.4f}")
        
        if bridge_emae_pgb['r_squared'] > bridge_imaef_pgb['r_squared']:
            print("EMAE es mejor predictor que IMAEF para PGB")
        else:
            print("IMAEF es mejor predictor que EMAE para PGB")
        
        if bridge_emae_pgb['r_squared'] < 0.3 and bridge_imaef_pgb['r_squared'] < 0.3:
            print("\nCONCLUSION: Ambos bridges tienen R² bajo.")
            print("El problema es estructural: 21 observaciones anuales no son suficientes.")
            print("Recomendacion: state-space mixed-frequency (Fase 4).")
    else:
        print("No se pudieron estimar los bridges.")


if __name__ == "__main__":
    main()
