"""Audit Phase 2 results and check PGB current prices option."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("C:/Users/Usuario/Desktop/Análisis PEP - BEM")

print("=" * 70)
print("AUDITORIA FASE 2")
print("=" * 70)
print()

# 1. EMAE validation
val = pd.read_csv(ROOT / "data/analytics/emae_validation.csv")
print("--- Validacion IMAEF vs EMAE ---")
for _, row in val.iterrows():
    print(f"  {row['metric']}: {row['value']}")
print()

# 2. EMAE bridge
bridge_diag = pd.read_csv(ROOT / "data/analytics/bridge_emae_diagnostics.csv")
print("--- Bridge IMAEF->EMAE ---")
for _, row in bridge_diag.iterrows():
    print(f"  {row['metric']}: {row['value']}")
print()

# 3. EMAE->PGB bridge
emae_pgb = pd.read_csv(ROOT / "data/analytics/bridge_emae_pgb_diagnostics.csv")
print("--- Bridge EMAE->PGB vs IMAEF->PGB ---")
print(emae_pgb.to_string())
print()

# 4. Recursive eval
eval_df = pd.read_csv(ROOT / "data/analytics/eval_emae_recursive.csv")
print("--- Evaluacion recursiva IMAEF->EMAE ---")
print(f"  Forecasts: {len(eval_df)}")
print(f"  emae_actual non-null: {eval_df['emae_actual'].notna().sum()}")
print(f"  emae_pred non-null: {eval_df['emae_pred'].notna().sum()}")
errors = eval_df["error"].dropna()
if len(errors) > 0:
    print(f"  RMSE: {np.sqrt(np.mean(errors**2)):.6f}")
    print(f"  MAE: {np.mean(np.abs(errors)):.6f}")
    dir_acc = eval_df["dir_correct"].mean() * 100
    print(f"  Directional Accuracy: {dir_acc:.1f}%")
print()

# 5. Check PGB data
print("--- PGB Data ---")
pgb_path = ROOT / "data/analytics/pgb_annual.parquet"
if pgb_path.exists():
    pgb = pd.read_parquet(pgb_path)
    print(f"  PGB shape: {pgb.shape}")
    print(f"  PGB columns: {pgb.columns.tolist()}")
    print(f"  PGB date range: {pgb.index.min()} to {pgb.index.max()}")
else:
    print("  PGB annual not found at expected path")
    for p in ROOT.glob("**/pgb*.parquet"):
        print(f"  Found: {p}")

# 6. Check if PGB current prices exists
print()
print("--- PGB Precios Corrientes ---")
for p in ROOT.glob("**/*pgb*"):
    if p.is_file():
        print(f"  File: {p}")
        if p.suffix == ".parquet":
            try:
                df = pd.read_parquet(p)
                print(f"    Shape: {df.shape}, Columns: {df.columns.tolist()}")
            except:
                print("    Could not read")
        elif p.suffix == ".csv":
            try:
                df = pd.read_csv(p)
                print(f"    Shape: {df.shape}, Columns: {df.columns.tolist()}")
            except:
                print("    Could not read")

print()
print("=" * 70)
print("CONCLUSIONES FASE 2")
print("=" * 70)
print()
print("1. EMAE real descargado de datos.gob.ar (266 meses, 2004-2026)")
print("2. IMAEF vs EMAE: correlacion contemporanea -0.08 (NO significativa)")
print("3. IMAEF y EMAE tienen ciclos DESACOPLADOS")
print("4. Bridge IMAEF->EMAE: R2 = 0.007 (cero poder explicativo)")
print("5. Bridge EMAE->PGB: R2 = 0.001 (peor que IMAEF->PGB con R2=0.004)")
print("6. EMAE NO sirve como target auxiliar para el bridge")
print("7. El problema es estructural: TdF tiene ciclo propio (ZAL + turismo + petroleo)")
print("8. Recomendacion: state-space mixed-frequency (Fase 4) o predictores locales")
