"""Verificar coeficientes del bridge y regresión."""
import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path

DATA = Path("data/analytics")

imaef = pd.read_parquet(DATA / "imaef_monthly.parquet")
pgb = pd.read_parquet(DATA / "target_pgb_annual.parquet")

# IMAEF anual
imaef_copy = imaef.copy()
imaef_copy['year'] = imaef_copy.index.year
imaef_annual = imaef_copy.groupby('year')[['factor_demanda_interna', 'factor_turismo', 'factor_industria_hidrocarburos', 'imaef_factor']].mean()

# PGB anual
pgb_copy = pgb.copy()
pgb_copy['year'] = pgb_copy.index.year
pgb_annual = pgb_copy[['pgb_growth']].copy()
pgb_annual.index = pgb_annual.index.year
pgb_annual.index.name = 'year'

merged = imaef_annual.join(pgb_annual, how='inner').dropna()

# Regresión 1: sin dummies
print("=" * 60)
print("REGRESIÓN 1: SIN DUMMIES")
print("=" * 60)
y = merged['pgb_growth']
X = sm.add_constant(merged['imaef_factor'])
model1 = sm.OLS(y, X).fit()
print(f"R²: {model1.rsquared:.3f}")
print(f"BIC: {model1.bic:.2f}")
print(f"Intercepto: {model1.params['const']:.4f}")
print(f"Beta IMAEF: {model1.params['imaef_factor']:.4f}")

# Regresión 2: con dummies
print("\n" + "=" * 60)
print("REGRESIÓN 2: CON DUMMIES")
print("=" * 60)
X2 = sm.add_constant(merged['imaef_factor'])
X2['dummy_2010_12'] = ((merged.index >= 2010) & (merged.index <= 2012)).astype(int)
X2['dummy_2020'] = (merged.index == 2020).astype(int)
X2['dummy_2024'] = (merged.index == 2024).astype(int)

model2 = sm.OLS(y, X2).fit()
print(f"R²: {model2.rsquared:.3f}")
print(f"BIC: {model2.bic:.2f}")
print(f"\nCoeficientes:")
for name, val in model2.params.items():
    print(f"  {name}: {val:.4f}")

# Regresión 3: con pesos empíricos
print("\n" + "=" * 60)
print("REGRESIÓN 3: PESOS EMPÍRICOS + DUMMIES")
print("=" * 60)
# Factor ponderado empírico
w_dem = 0.535
w_tur = 0.179
w_ind = 0.287
merged['factor_empirico'] = (
    w_dem * merged['factor_demanda_interna'] +
    w_tur * merged['factor_turismo'] +
    w_ind * merged['factor_industria_hidrocarburos']
)

X3 = sm.add_constant(merged['factor_empirico'])
X3['dummy_2010_12'] = ((merged.index >= 2010) & (merged.index <= 2012)).astype(int)
X3['dummy_2020'] = (merged.index == 2020).astype(int)
X3['dummy_2024'] = (merged.index == 2024).astype(int)

model3 = sm.OLS(y, X3).fit()
print(f"R²: {model3.rsquared:.3f}")
print(f"BIC: {model3.bic:.2f}")
print(f"\nCoeficientes:")
for name, val in model3.params.items():
    print(f"  {name}: {val:.4f}")

# OOS RMSE verification
print("\n" + "=" * 60)
print("OOS RMSE VERIFICATION")
print("=" * 60)
eval_df = pd.read_csv("data/analytics/eval_bridge_mejorado.csv")
for scheme in eval_df['scheme'].unique():
    sub = eval_df[eval_df['scheme'] == scheme]
    rmse = np.sqrt((sub['error'] ** 2).mean())
    mae = sub['abs_error'].mean()
    correct_dir = ((sub['error'] < 0) == (sub['pgb_actual'] < sub['pgb_pred'])).sum() / len(sub) * 100
    print(f"{scheme}: RMSE={rmse:.4f}, MAE={mae:.4f}, DirAcc={correct_dir:.1f}%")

# Random walk y media histórica
print("\n" + "=" * 60)
print("BASELINES")
print("=" * 60)
pgb_growth = merged['pgb_growth'].dropna()
# Random walk: predicción = último valor observado
rw_errors = pgb_growth.iloc[1:] - pgb_growth.iloc[:-1].values
rw_rmse = np.sqrt((rw_errors ** 2).mean())
print(f"Random Walk RMSE: {rw_rmse:.4f}")

# Media histórica: predicción = media rolling
mean_rmse_list = []
for i in range(1, len(pgb_growth)):
    pred = pgb_growth.iloc[:i].mean()
    mean_rmse_list.append((pgb_growth.iloc[i] - pred) ** 2)
mean_rmse = np.sqrt(np.mean(mean_rmse_list))
print(f"Media Histórica RMSE: {mean_rmse:.4f}")
