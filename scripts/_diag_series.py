import pandas as pd

bem = pd.read_parquet('data/staged/bem_pep_ce_series.parquet')
print('=== All BEM/PEP/CE series ===')
for name in sorted(bem['series_name'].unique()):
    sub = bem[bem['series_name']==name]
    dmin = sub['date'].min()
    dmax = sub['date'].max()
    print(f'{name}: {len(sub)} obs, {dmin} to {dmax}')

print()
targeted = pd.read_parquet('data/staged/ipiec_targeted_series.parquet')
print('=== IPIEC targeted series ===')
for name in sorted(targeted['series_name'].unique()):
    sub = targeted[targeted['series_name']==name]
    dmin = sub['date'].min()
    dmax = sub['date'].max()
    print(f'{name}: {len(sub)} obs, {dmin} to {dmax}')
