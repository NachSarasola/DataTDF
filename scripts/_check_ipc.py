import pandas as pd
import numpy as np

# Check what IPC data we have
bem = pd.read_parquet('data/staged/bem_pep_ce_series.parquet')
ipc_series = bem[bem['canonical_series_name'].str.contains('IPC|ipc|Nivel', case=False, na=False)]
print('IPC series en bem_pep_ce:')
for _, row in ipc_series[['canonical_series_name','date','value']].head(30).iterrows():
    print(f"  {row['canonical_series_name']}: {row['date']} = {row['value']}")

print(f'\nTotal IPC rows: {len(ipc_series)}')
print(f'Date range: {ipc_series["date"].min()} to {ipc_series["date"].max()}')
print(f'\nUnique IPC series:')
for s in ipc_series['canonical_series_name'].unique():
    cnt = len(ipc_series[ipc_series['canonical_series_name']==s])
    print(f'  {s}: {cnt} obs')

# Check the raw IPC file from IPIEC
print('\n\n=== Raw IPC file 17_1_01 ===')
import openpyxl
import os
raw_path = 'data/raw/ipiec/17_1_01'
if os.path.exists(raw_path):
    files = os.listdir(raw_path)
    print(f'Files: {files}')
    for f in files:
        if f.endswith('.xlsx'):
            wb = openpyxl.load_workbook(os.path.join(raw_path, f), data_only=True)
            print(f'Sheets: {wb.sheetnames}')
            ws = wb.active
            print(f'Active sheet: {ws.title}, dims: {ws.dimensions}')
            for row in ws.iter_rows(min_row=1, max_row=15, values_only=True):
                print(f'  {row}')
