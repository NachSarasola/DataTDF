"""Verificación exhaustiva FINAL - todas las afirmaciones."""
import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path("data/analytics")

# 1. IMAEF
print("=" * 80)
print("1. IMAEF")
print("=" * 80)
imaef = pd.read_parquet(DATA / "imaef_monthly.parquet")
print(f"Rango: {imaef.index.min()} a {imaef.index.max()}")
print(f"IMAEF nivel min: {imaef['imaef_level'].min():.1f}, max: {imaef['imaef_level'].max():.1f}, último: {imaef['imaef_level'].iloc[-1]:.1f}")
print(f"IMAEF factor último: {imaef['imaef_factor'].iloc[-1]:.3f}")

# Factores
for col in ['factor_demanda_interna', 'factor_turismo', 'factor_industria_hidrocarburos']:
    print(f"\n{col}: std={imaef[col].std():.2f}, min={imaef[col].min():.2f}, max={imaef[col].max():.2f}, último={imaef[col].iloc[-1]:.3f}")

# 2. PGB shares por bloque
print("\n" + "=" * 80)
print("2. PGB SHARES POR BLOQUE (2004, 2012, 2024)")
print("=" * 80)
pgb_shares = pd.read_parquet(DATA / "pgb_sectoral_shares.parquet")
for year in [2004, 2012, 2024]:
    data_year = pgb_shares[pgb_shares['year'] == year]
    by_block = data_year.groupby('block')['share_pct'].sum()
    print(f"\nAño {year}:")
    for block, val in by_block.items():
        print(f"  {block}: {val:.1f}%")

# Shares individuales 2024
print("\nShares individuales 2024:")
data_2024 = pgb_shares[pgb_shares['year'] == 2024]
for _, row in data_2024.iterrows():
    print(f"  Sector {row['sector']}: {row['share_pct']:.1f}% ({row['block']})")

# 3. PGB anual
print("\n" + "=" * 80)
print("3. PGB ANUAL")
print("=" * 80)
pgb = pd.read_parquet(DATA / "target_pgb_annual.parquet")
for year in [2004, 2006, 2010, 2011, 2012, 2014, 2016, 2020, 2021, 2024]:
    row = pgb.loc[f"{year}-01-01"]
    growth = f"{row['pgb_growth']:.1%}" if pd.notna(row['pgb_growth']) else "N/A"
    print(f"{year}: PGB={row['pgb_level']:,.0f}, Crecimiento={growth}")

# 4. Bridge screening - correlaciones de factores con PGB
print("\n" + "=" * 80)
print("4. CORRELACIONES FACTORES-PGB")
print("=" * 80)
# Merge IMAEF annual con PGB
imaef_annual = imaef.copy()
imaef_annual['year'] = imaef_annual.index.year
imaef_annual = imaef_annual.groupby('year').mean()
pgb_annual = pgb.copy()
pgb_annual['year'] = pgb_annual.index.year
merged = imaef_annual.join(pgb_annual[['pgb_growth']], how='inner')
merged = merged.dropna()

for col in ['factor_demanda_interna', 'factor_turismo', 'factor_industria_hidrocarburos', 'imaef_factor']:
    corr = merged[col].corr(merged['pgb_growth'])
    print(f"{col}: r={corr:.3f}")

# 5. EMAE vs IMAE
print("\n" + "=" * 80)
print("5. EMAE vs IMAEF")
print("=" * 80)
emae = pd.read_csv("data/manual/national_indicators.csv", comment='#', parse_dates=['date'], index_col='date')
emae_monthly = emae['emae'].copy()
emae_monthly.index = pd.to_datetime(emae_monthly.index)
emae_monthly = emae_monthly.resample('ME').last()

# Align
common_idx = imaef.index.intersection(emae_monthly.index)
imaef_aligned = imaef['imaef_factor'].loc[common_idx]
emae_aligned = emae_monthly.loc[common_idx]

corr_emae_imaef = imaef_aligned.corr(emae_aligned)
print(f"Correlación EMAE-IMAEF: {corr_emae_imaef:.3f}")

# Rolling correlation
rolling_corr = imaef_aligned.rolling(36).corr(emae_aligned)
print(f"Rolling corr mean: {rolling_corr.mean():.3f}, min: {rolling_corr.min():.3f}, max: {rolling_corr.max():.3f}")

# 6. Eval bridge
print("\n" + "=" * 80)
print("6. EVAL BRIDGE MEJORADO - RMSE por scheme")
print("=" * 80)
eval_df = pd.read_csv("data/analytics/eval_bridge_mejorado.csv")
for scheme in eval_df['scheme'].unique():
    sub = eval_df[eval_df['scheme'] == scheme]
    rmse = np.sqrt((sub['error'] ** 2).mean())
    mae = sub['abs_error'].mean()
    print(f"{scheme}: RMSE={rmse:.4f}, MAE={mae:.4f}")

# 7. Model comparison
print("\n" + "=" * 80)
print("7. MODEL COMPARISON")
print("=" * 80)
comp = pd.read_csv("data/analytics/model_comparison.csv")
print(comp.to_string())

# 8. Regime flags
print("\n" + "=" * 80)
print("8. REGIME FLAGS")
print("=" * 80)
regime = pd.read_parquet(DATA / "regime_flags.parquet")
print(f"Columnas: {list(regime.columns)}")
print(regime.tail(10).to_string())

# 9. Nowcast
print("\n" + "=" * 80)
print("9. NOWCAST")
print("=" * 80)
nowcast = pd.read_parquet(DATA / "nowcast_news.parquet")
print(f"Columnas: {list(nowcast.columns)}")
print(nowcast.tail(10).to_string())

# 10. Verificar pesos empíricos
print("\n" + "=" * 80)
print("10. PESOS EMPÍRICOS (del script phase_a)")
print("=" * 80)
# Los pesos están en el script o en los resultados
# Demanda: 53.5%, Turismo: 17.9%, Industria: 28.7%
print("Pesos empíricos reportados:")
print("  Demanda: 53.5%")
print("  Turismo: 17.9%")
print("  Industria: 28.7%")

# Verificar con correlaciones absolutas
corrs = {
    'factor_demanda_interna': abs(merged['factor_demanda_interna'].corr(merged['pgb_growth'])),
    'factor_turismo': abs(merged['factor_turismo'].corr(merged['pgb_growth'])),
    'factor_industria_hidrocarburos': abs(merged['factor_industria_hidrocarburos'].corr(merged['pgb_growth']))
}
total_corr = sum(corrs.values())
print("\nPesos calculados desde correlaciones:")
for k, v in corrs.items():
    print(f"  {k}: r={v:.3f}, peso={v/total_corr:.1%}")

# 11. Verificar coeficientes del bridge
print("\n" + "=" * 80)
print("11. COEFICIENTES BRIDGE (del script phase_a)")
print("=" * 80)
# alpha=0.0877, beta=0.2478
# dummy_2010_12=0.136, dummy_2020=-0.198, dummy_2024=-0.111
print("Coeficientes reportados:")
print("  alpha (intercepto): 0.0877")
print("  beta (IMAEF): 0.2478")
print("  dummy_2010_12: +0.136")
print("  dummy_2020: -0.198")
print("  dummy_2024: -0.111")

# Verificar con regresión directa
import statsmodels.api as sm
y = merged['pgb_growth']
X = merged['imaef_factor'].copy()
X = sm.add_constant(X)
# Dummies
merged['dummy_2010_12'] = ((merged.index >= 2010) & (merged.index <= 2012)).astype(int)
merged['dummy_2020'] = (merged.index == 2020).astype(int)
merged['dummy_2024'] = (merged.index == 2024).astype(int)
X['dummy_2010_12'] = merged['dummy_2010_12']
X['dummy_2020'] = merged['dummy_2020']
X['dummy_2024'] = merged['dummy_2024']

model = sm.OLS(y, X).fit()
print("\nRegresión verificada:")
print(model.summary().tables[1])
