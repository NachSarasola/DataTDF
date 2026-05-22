"""Fase 2.3: Bridge IMAEF -> EMAE mensual.

Bridge simple: emae_growth_t = alpha + beta * imaef_factor_t + epsilon
Evaluacion recursiva out-of-sample.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]


def load_data():
    """Load IMAEF monthly and EMAE national series."""
    # IMAEF
    imaef_path = ROOT / "data" / "analytics" / "imaef_monthly.parquet"
    imaef = pd.read_parquet(imaef_path)
    imaef.index = pd.to_datetime(imaef.index)
    
    # EMAE
    emae_path = ROOT / "data" / "manual" / "national_indicators.csv"
    emae_df = pd.read_csv(emae_path, comment="#")
    emae_df["date"] = pd.to_datetime(emae_df["date"])
    emae_df = emae_df.set_index("date")
    emae_df.index = emae_df.index + pd.offsets.MonthEnd(0)
    
    # Align by month period
    imaef["month"] = imaef.index.to_period("M")
    emae_df["month"] = emae_df.index.to_period("M")
    
    # Merge
    merged = pd.merge(imaef, emae_df[["emae", "month"]], on="month", how="inner")
    merged = merged.set_index(imaef.index[:len(merged)])
    merged = merged.drop(columns=["month"])
    
    return merged, merged


def fit_bridge_simple(imaef_train, emae_train):
    """Fit simple bridge: emae_growth = alpha + beta * imaef_factor."""
    imaef_growth = imaef_train["imaef_level"].pct_change()
    emae_growth = emae_train["emae"].pct_change()
    
    valid = pd.DataFrame({
        "imaef_growth": imaef_growth,
        "emae_growth": emae_growth,
    }).dropna()
    
    if len(valid) < 10:
        return None
    
    X = valid["imaef_growth"].values
    y = valid["emae_growth"].values
    
    # OLS
    X_matrix = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(X_matrix, y, rcond=None)[0]
    
    # Predictions and residuals
    y_pred = X_matrix @ beta
    residuals = y - y_pred
    
    # R-squared
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # Standard errors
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


def predict_bridge(result, imaef_new, imaef_last_train):
    """Predict EMAE growth using bridge results."""
    # Compute growth from last training observation to first test observation
    imaef_last = imaef_last_train["imaef_level"].iloc[-1]
    imaef_first = imaef_new["imaef_level"].iloc[0]
    imaef_growth = (imaef_first - imaef_last) / imaef_last
    
    emae_pred = result["alpha"] + result["beta"] * imaef_growth
    return emae_pred


def evaluate_recursive(imaef, emae, min_train=60, forecast_horizon=1):
    """Recursive out-of-sample evaluation."""
    dates = imaef.index
    n = len(dates)
    
    results = []
    
    for t in range(min_train, n - forecast_horizon):
        # Train set
        imaef_train = imaef.iloc[:t]
        emae_train = emae.iloc[:t]
        
        # Fit bridge
        bridge_result = fit_bridge_simple(imaef_train, emae_train)
        if bridge_result is None:
            continue
        
        # Forecast
        imaef_test = imaef.iloc[t:t+forecast_horizon]
        emae_test = emae.iloc[t:t+forecast_horizon]
        
        emae_pred = predict_bridge(bridge_result, imaef_test, imaef_train)
        emae_actual = (emae_test["emae"].iloc[0] - emae_train["emae"].iloc[-1]) / emae_train["emae"].iloc[-1]
        
        # Directional accuracy
        if t > 0:
            emae_prev = emae.iloc[t-1]["emae"]
            actual_direction = np.sign(emae_actual)
            pred_direction = np.sign(emae_pred.iloc[0] if isinstance(emae_pred, pd.Series) else emae_pred)
            dir_correct = int(actual_direction == pred_direction)
        else:
            dir_correct = 0
        
        results.append({
            "date": dates[t],
            "emae_actual": emae_actual,
            "emae_pred": emae_pred.iloc[0] if isinstance(emae_pred, pd.Series) else emae_pred,
            "error": emae_actual - (emae_pred.iloc[0] if isinstance(emae_pred, pd.Series) else emae_pred),
            "dir_correct": dir_correct,
            "r_squared": bridge_result["r_squared"],
            "beta": bridge_result["beta"],
            "beta_p": bridge_result["beta_p"],
            "n_train": t,
        })
    
    return pd.DataFrame(results)


def compute_metrics(eval_df):
    """Compute evaluation metrics."""
    if eval_df.empty:
        return {}
    
    errors = eval_df["error"].dropna()
    actual = eval_df["emae_actual"].dropna()
    
    if len(errors) == 0 or len(actual) == 0:
        return {"n_forecasts": len(eval_df)}
    
    rmse = np.sqrt(np.mean(errors**2))
    mae = np.mean(np.abs(errors))
    
    # MAPE (handle zeros)
    valid_mape = actual[actual != 0]
    if len(valid_mape) > 0:
        mape = np.mean(np.abs(errors.loc[valid_mape.index] / valid_mape)) * 100
    else:
        mape = np.nan
    
    # Directional accuracy
    dir_acc = eval_df["dir_correct"].mean() * 100
    
    # Compare with random walk
    rw_errors = actual.diff().dropna()
    rw_rmse = np.sqrt(np.mean(rw_errors**2)) if len(rw_errors) > 0 else np.nan
    
    # Compare with historical mean
    hist_mean = actual.expanding().mean()
    hist_errors = actual - hist_mean.shift(1)
    hist_rmse = np.sqrt(np.mean(hist_errors.dropna()**2)) if len(hist_errors.dropna()) > 0 else np.nan
    
    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "directional_accuracy": dir_acc,
        "rw_rmse": rw_rmse,
        "hist_mean_rmse": hist_rmse,
        "rmse_vs_rw": rmse / rw_rmse if rw_rmse > 0 else np.nan,
        "rmse_vs_hist": rmse / hist_rmse if hist_rmse > 0 else np.nan,
        "n_forecasts": len(eval_df),
    }


def main():
    print("=" * 70)
    print("FASE 2.3: Bridge IMAEF -> EMAE Mensual")
    print("=" * 70)
    print()
    
    imaef, emae = load_data()
    print(f"Sample: {imaef.index.min().date()} to {imaef.index.max().date()}")
    print(f"Observations: {len(imaef)}")
    print()
    
    # Fit bridge on full sample
    print("-" * 50)
    print("Bridge en muestra completa")
    print("-" * 50)
    bridge_full = fit_bridge_simple(imaef, emae)
    if bridge_full:
        print(f"alpha: {bridge_full['alpha']:.6f} (t={bridge_full['alpha_t']:.2f}, p={bridge_full['alpha_p']:.4f})")
        print(f"beta:  {bridge_full['beta']:.6f} (t={bridge_full['beta_t']:.2f}, p={bridge_full['beta_p']:.4f})")
        print(f"R²:    {bridge_full['r_squared']:.4f}")
        print(f"N obs: {bridge_full['n_obs']}")
    print()
    
    # Recursive evaluation
    print("-" * 50)
    print("Evaluacion recursiva out-of-sample")
    print("-" * 50)
    eval_df = evaluate_recursive(imaef, emae, min_train=60, forecast_horizon=1)
    
    if not eval_df.empty:
        metrics = compute_metrics(eval_df)
        if "rmse" in metrics:
            print(f"RMSE:              {metrics['rmse']:.6f}")
            print(f"MAE:               {metrics['mae']:.6f}")
            print(f"MAPE:              {metrics['mape']:.2f}%")
            print(f"Directional Acc:   {metrics['directional_accuracy']:.1f}%")
            print(f"RW RMSE:           {metrics['rw_rmse']:.6f}")
            print(f"Hist Mean RMSE:    {metrics['hist_mean_rmse']:.6f}")
            print(f"RMSE vs RW:        {metrics['rmse_vs_rw']:.4f}")
            print(f"RMSE vs Hist Mean: {metrics['rmse_vs_hist']:.4f}")
            print(f"N forecasts:       {metrics['n_forecasts']}")
        else:
            print("No se pudieron calcular metricas (posiblemente por datos faltantes)")
            print(f"N forecasts: {metrics.get('n_forecasts', 0)}")
    print()
    
    # Save results
    output_path = ROOT / "data" / "analytics" / "eval_emae_recursive.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if not eval_df.empty:
        eval_df.to_csv(output_path, index=False)
        print(f"Evaluation saved to {output_path}")
    
    # Save bridge diagnostics
    diag_path = ROOT / "data" / "analytics" / "bridge_emae_diagnostics.csv"
    if bridge_full:
        diag_df = pd.DataFrame({
            "metric": ["alpha", "beta", "alpha_se", "beta_se", "alpha_t", "beta_t", "alpha_p", "beta_p", "r_squared", "n_obs"],
            "value": [
                bridge_full["alpha"],
                bridge_full["beta"],
                bridge_full["alpha_se"],
                bridge_full["beta_se"],
                bridge_full["alpha_t"],
                bridge_full["beta_t"],
                bridge_full["alpha_p"],
                bridge_full["beta_p"],
                bridge_full["r_squared"],
                bridge_full["n_obs"],
            ],
        })
        diag_df.to_csv(diag_path, index=False)
        print(f"Diagnostics saved to {diag_path}")
    
    # Summary
    print()
    print("=" * 70)
    print("RESUMEN BRIDGE IMAEF -> EMAE")
    print("=" * 70)
    
    if bridge_full and not eval_df.empty:
        print(f"R² (in-sample): {bridge_full['r_squared']:.4f}")
        
        if "rmse" in metrics:
            print(f"RMSE (OOS):     {metrics['rmse']:.6f}")
            print(f"Dir Acc:        {metrics['directional_accuracy']:.1f}%")
            
            if metrics['rmse_vs_rw'] < 1:
                print("Bridge mejor que Random Walk: SI")
            else:
                print("Bridge mejor que Random Walk: NO")
            
            if metrics['directional_accuracy'] > 55:
                print("Precision direccional: Aceptable (>55%)")
            else:
                print("Precision direccional: Baja (<55%)")
        else:
            print("RMSE (OOS):     No calculable")
            print("Dir Acc:        No calculable")
        
        if bridge_full['r_squared'] < 0.1:
            print("\nCONCLUSION: El bridge IMAEF->EMAE tiene poder predictivo muy limitado.")
            print("El IMAEF (TdF) y el EMAE (nacional) tienen ciclos desacoplados.")
            print("Recomendacion: considerar state-space (Fase 4) o buscar predictores locales.")
    else:
        print("No se pudo estimar el bridge con los datos disponibles.")


if __name__ == "__main__":
    main()
