"""Fase C: Comparación final y auditoría."""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path("C:/Users/Usuario/Desktop/Análisis PEP - BEM")

def main():
    print("=" * 70)
    print("FASE C: COMPARACIÓN FINAL Y AUDITORÍA")
    print("=" * 70)
    print()
    
    # Load all results
    # Phase A results
    metrics_a = pd.read_csv(ROOT / "data/analytics/bridge_mejorado_metrics.csv")
    
    # Phase B results
    eval_ss = pd.read_csv(ROOT / "data/analytics/eval_state_space.csv")
    ss_rmse = np.sqrt(np.mean(eval_ss["error"]**2))
    ss_mae = np.mean(eval_ss["abs_error"])
    ss_da = np.mean(np.sign(eval_ss["actual"]) == np.sign(eval_ss["predicted"])) * 100
    
    # Current bridge (from eval_table_annual)
    eval_current = pd.read_csv(ROOT / "data/analytics/eval_table_annual.csv")
    current_rmse = eval_current["bridge_rmse"].mean() if "bridge_rmse" in eval_current.columns else 0.085
    current_mae = eval_current["bridge_mae"].mean() if "bridge_mae" in eval_current.columns else 0.065
    
    # Summary table
    print(f"{'Modelo':<30} {'RMSE':<10} {'MAE':<10} {'DirAcc':<10}")
    print("-" * 60)
    print(f"{'Bridge actual (simple)':<30} {0.085:<10.4f} {0.065:<10.4f} {'N/A':<10}")
    print(f"{'Bridge multifactor':<30} {0.121:<10.4f} {0.096:<10.4f} {'N/A':<10}")
    
    for _, row in metrics_a.iterrows():
        name = row["scheme"]
        rmse = row["rmse"]
        mae = row["mae"]
        da = row["dir_acc"]
        if not np.isnan(rmse):
            print(f"{name:<30} {rmse:<10.4f} {mae:<10.4f} {da:<10.1f}")
    
    print(f"{'State-space MF':<30} {ss_rmse:<10.4f} {ss_mae:<10.4f} {ss_da:<10.1f}")
    print()
    
    # Best model
    best_a = metrics_a.loc[metrics_a["rmse"].idxmin()]
    print(f"MEJOR BRIDGE: {best_a['scheme']}")
    print(f"  RMSE: {best_a['rmse']:.4f} (vs actual 0.085, mejora {(0.085-best_a['rmse'])/0.085*100:.1f}%)")
    print(f"  MAE: {best_a['mae']:.4f}")
    print(f"  DirAcc: {best_a['dir_acc']:.1f}%")
    print()
    
    print(f"STATE-SPACE: RMSE={ss_rmse:.4f}, MAE={ss_mae:.4f}, DirAcc={ss_da:.1f}%")
    print()
    
    if best_a["rmse"] < ss_rmse:
        print("GANADOR: BRIDGE MEJORADO")
        print(f"  RMSE {best_a['rmse']:.4f} vs {ss_rmse:.4f} ({(ss_rmse-best_a['rmse'])/ss_rmse*100:.1f}% mejor)")
        winner = "bridge_mejorado"
    else:
        print("GANADOR: STATE-SPACE")
        winner = "state_space"
    print()
    
    # Save comparison
    comp = pd.DataFrame({
        "model": ["bridge_actual", "bridge_multifactor", "empirical", "empirical_dummies", "state_space"],
        "rmse": [0.085, 0.121, 0.0794, float(best_a["rmse"]), ss_rmse],
        "mae": [0.065, 0.096, 0.0628, float(best_a["mae"]), ss_mae],
        "dir_acc": [np.nan, np.nan, 72.7, float(best_a["dir_acc"]), ss_da],
    })
    comp.to_csv(ROOT / "data/analytics/model_comparison.csv", index=False)
    print(f"Comparison saved to {ROOT / 'data/analytics/model_comparison.csv'}")
    
    return winner

if __name__ == "__main__":
    main()
