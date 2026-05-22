"""Debug: correlaciones factores-PGB - corregido."""
import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path("data/analytics")

imaef = pd.read_parquet(DATA / "imaef_monthly.parquet")
pgb = pd.read_parquet(DATA / "target_pgb_annual.parquet")

# IMAEF anual
imaef_copy = imaef.copy()
imaef_copy['year'] = imaef_copy.index.year
imaef_annual = imaef_copy.groupby('year')[['factor_demanda_interna', 'factor_turismo', 'factor_industria_hidrocarburos', 'imaef_factor']].mean()

# PGB anual - extraer año del index
pgb_copy = pgb.copy()
pgb_copy['year'] = pgb_copy.index.year
pgb_annual = pgb_copy[['pgb_growth']].copy()
pgb_annual.index = pgb_annual.index.year  # Ahora el índice es el año (int)
pgb_annual.index.name = 'year'

print("IMAEF anual index:", imaef_annual.index.tolist()[:5])
print("PGB anual index:", pgb_annual.index.tolist()[:5])

# Merge
merged = imaef_annual.join(pgb_annual, how='inner')
merged = merged.dropna()
print(f"\nMerged: {merged.shape[0]} obs")
print(merged.to_string())

# Correlaciones
print("\n" + "=" * 60)
print("CORRELACIONES FACTORES-PGB")
print("=" * 60)
for col in ['factor_demanda_interna', 'factor_turismo', 'factor_industria_hidrocarburos', 'imaef_factor']:
    corr = merged[col].corr(merged['pgb_growth'])
    print(f"{col}: r={corr:.3f}")

# Pesos empíricos
corrs = {
    'factor_demanda_interna': abs(merged['factor_demanda_interna'].corr(merged['pgb_growth'])),
    'factor_turismo': abs(merged['factor_turismo'].corr(merged['pgb_growth'])),
    'factor_industria_hidrocarburos': abs(merged['factor_industria_hidrocarburos'].corr(merged['pgb_growth']))
}
total_corr = sum(corrs.values())
print("\nPesos empíricos (basados en correlación absoluta):")
for k, v in corrs.items():
    print(f"  {k}: r={v:.3f}, peso={v/total_corr:.1%}")
