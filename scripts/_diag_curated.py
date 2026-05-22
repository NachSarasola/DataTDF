import pandas as pd

# Check curated panel for physical/quantity series
panel = pd.read_parquet('data/curated/series_panel.parquet')
print('=== Curated panel unique series_uids ===')
for uid in sorted(panel['series_uid'].unique()):
    sub = panel[panel['series_uid']==uid]
    dmin = sub['date'].min()
    dmax = sub['date'].max()
    print(f'{uid}: {len(sub)} obs, {dmin} to {dmax}')
