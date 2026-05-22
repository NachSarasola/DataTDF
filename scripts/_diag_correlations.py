import pandas as pd
import numpy as np

target = pd.read_parquet('data/analytics/target_vabk_q.parquet')
indicators = pd.read_parquet('data/analytics/indicators_m.parquet')

ind_q = indicators.resample('QE').mean()
target_aligned = target[['pgb_growth']].copy()
target_aligned.index = pd.DatetimeIndex(target_aligned.index)

print('=== ALL indicators: correlation with VAB growth (quarterly) ===')
print(f'{"Series":<40s} {"Corr":>8s} {"Block":<25s}')
print('-' * 75)

meta = pd.read_csv('data/analytics/modeling_transforms.csv')
block_map = dict(zip(meta['label'], meta['block']))

corrs = []
for s in indicators.columns:
    if s in ind_q.columns:
        aligned = pd.concat([ind_q[s], target_aligned['pgb_growth']], axis=1).dropna()
        if len(aligned) > 20:
            corr = aligned.iloc[:,0].corr(aligned.iloc[:,1])
            block = block_map.get(s, '?')
            corrs.append((s, corr, block))

for s, corr, block in sorted(corrs, key=lambda x: x[1]):
    marker = '***' if corr < -0.10 else ('**' if corr < -0.05 else ('*' if corr > 0.10 else ''))
    print(f'{s:<40s} {corr:+.4f} {block:<25s} {marker}')

print()
print('=== Summary by block ===')
for block in ['demanda_interna', 'turismo', 'industria_hidrocarburos']:
    block_corrs = [c for s, c, b in corrs if b == block]
    if block_corrs:
        print(f'{block}: mean_corr={np.mean(block_corrs):+.4f}, n_neg={sum(1 for c in block_corrs if c < 0)}/{len(block_corrs)}')
