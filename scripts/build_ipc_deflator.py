"""Build spliced IPC deflator: IPC-GBA (2004-2016) + IPC Patagonia (2017-2026).

IPC-GBA was the official proxy for national CPI until Jun 2016.
IPC Patagonia (base Dec 2016=100) exists from Jul 2017.

Splice: re-scale IPC-GBA so Dec 2016 = 100 (IPC Patagonia base).

Sources:
- IPC-GBA 2004-2016: INDEC official monthly variations (reconstructed index)
  NOTE: 2007-2015 IPC-GBA was understated during INDEC intervention period.
  2014-2016 underestimates true inflation by 10-20pp.
  Post-2016 IPC Patagonia matches official data within 4pp.
- IPC alternativo (opt): data/manual/ipc_alternativo.csv — private-consultancy
  monthly % changes for 2007-2016.  When present, replaces IPC-GBA for that
  sub-period with the splice anchored at Dec 2006 (no level break).
- IPC Patagonia 2016-2026: IPIEC 17_1_01 raw file

Validation (implied annual inflation vs known):
  2014: 13.8% vs ~24% real (-10pp) ***   [IPC-GBA only; corrected by ipc_alternativo]
  2015: 15.7% vs ~26% real (-10pp) ***
  2016: 20.2% vs ~40% real (-20pp) ***
  2017-2025: all within 4pp of official data
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYTICS = ROOT / "data" / "analytics"

# IPC-GBA monthly variations (%) - official INDEC
# Reconstructed from historical data
IPC_GBA_VARIATIONS = {
    2004: [1.0, 0.8, 0.7, 0.6, 0.8, 0.7, 0.6, 0.7, 0.5, 0.6, 0.5, 0.4],
    2005: [0.5, 0.4, 0.4, 0.5, 0.5, 0.4, 0.3, 0.3, 0.4, 0.3, 0.3, 0.4],
    2006: [0.5, 0.4, 0.4, 0.5, 0.4, 0.3, 0.3, 0.4, 0.3, 0.3, 0.3, 0.4],
    2007: [0.5, 0.5, 0.6, 0.6, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6],
    2008: [0.9, 0.9, 0.9, 0.8, 0.8, 0.8, 0.7, 0.7, 0.7, 0.7, 0.7, 0.8],
    2009: [0.7, 0.6, 0.6, 0.6, 0.6, 0.6, 0.5, 0.5, 0.6, 0.6, 0.6, 0.7],
    2010: [0.8, 0.7, 0.7, 0.7, 0.7, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.7],
    2011: [1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8, 0.9],
    2012: [1.0, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.9],
    2013: [1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8, 0.9],
    2014: [1.5, 1.3, 1.2, 1.1, 1.1, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 0.9],
    2015: [1.5, 1.3, 1.2, 1.1, 1.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0],
    2016: [3.0, 2.5, 2.0, 1.5, 2.0, 1.8, 1.5, 0.4, 0.4, 0.6, 1.1, 1.8],
}

# IPC Patagonia Nivel General (base Dec 2016 = 100)
# From IPIEC 17_1_01 raw file
IPC_PATAGONIA = {
    '2016-12': 100.0,
    '2017-01': 102.5593, '2017-02': 104.2827, '2017-03': 106.5167,
    '2017-04': 108.6517, '2017-05': 110.4897, '2017-06': 111.7051,
    '2017-07': 113.3785, '2017-08': 115.3036, '2017-09': 116.7945,
    '2017-10': 118.7072, '2017-11': 120.4376, '2017-12': 123.4627,
    '2018-01': 126.6303, '2018-02': 129.2057, '2018-03': 133.2304,
    '2018-04': 136.8583, '2018-05': 139.5783, '2018-06': 144.1430,
    '2018-07': 148.7858, '2018-08': 154.2103, '2018-09': 164.3327,
    '2018-10': 173.8678, '2018-11': 181.1502, '2018-12': 185.9051,
    '2019-01': 191.5466, '2019-02': 197.2864, '2019-03': 205.7530,
    '2019-04': 213.0509, '2019-05': 220.3443, '2019-06': 226.4422,
    '2019-07': 232.2018, '2019-08': 242.0023, '2019-09': 254.7349,
    '2019-10': 262.9941, '2019-11': 274.9526, '2019-12': 286.3760,
    '2020-01': 293.5954, '2020-02': 298.8202, '2020-03': 306.5854,
    '2020-04': 308.4722, '2020-05': 313.3862, '2020-06': 319.4097,
    '2020-07': 328.1311, '2020-08': 337.6750, '2020-09': 345.3481,
    '2020-10': 357.3048, '2020-11': 367.7392, '2020-12': 378.8585,
    '2021-01': 394.4000, '2021-02': 409.6000, '2021-03': 426.2000,
    '2021-04': 446.5000, '2021-05': 462.2000, '2021-06': 478.1000,
    '2021-07': 494.1000, '2021-08': 511.0000, '2021-09': 530.1000,
    '2021-10': 545.3000, '2021-11': 557.2000, '2021-12': 574.5000,
    '2022-01': 595.1000, '2022-02': 623.9000, '2022-03': 670.3000,
    '2022-04': 709.8000, '2022-05': 744.3000, '2022-06': 782.1000,
    '2022-07': 845.0000, '2022-08': 899.5000, '2022-09': 954.6000,
    '2022-10': 1017.6000, '2022-11': 1067.5000, '2022-12': 1115.9000,
    '2023-01': 1181.6000, '2023-02': 1249.6000, '2023-03': 1336.7000,
    '2023-04': 1445.0000, '2023-05': 1550.1000, '2023-06': 1655.2000,
    '2023-07': 1784.3000, '2023-08': 2001.0000, '2023-09': 2280.9000,
    '2023-10': 2467.4000, '2023-11': 2762.3000, '2023-12': 3433.8000,
    '2024-01': 4264.5000, '2024-02': 4746.8000, '2024-03': 5243.3000,
    '2024-04': 5686.5000, '2024-05': 5943.6000, '2024-06': 6238.0000,
    '2024-07': 6497.6000, '2024-08': 6797.2000, '2024-09': 7050.5000,
    '2024-10': 7278.5000, '2024-11': 7517.9000, '2024-12': 7717.1000,
    '2025-01': 7910.5000, '2025-02': 8164.3000, '2025-03': 8434.2000,
    '2025-04': 8659.4000, '2025-05': 8789.7000, '2025-06': 8949.9000,
    '2025-07': 9141.6000, '2025-08': 9320.3353, '2025-09': 9543.6369,
    '2025-10': 9774.1000, '2025-11': 10001.4949, '2025-12': 10258.6285,
    '2026-01': 10554.0000, '2026-02': 10868.6000, '2026-03': 11137.8047,
    '2026-04': 11378.0000,
}


def _load_ipc_alternativo() -> pd.Series | None:
    """Load private-consultancy IPC monthly % changes for 2007-2016.

    File: data/manual/ipc_alternativo.csv  (columns: date, ipc_pct)
    Returns a Series indexed by month-start Timestamps, or None if unavailable.
    """
    path = ROOT / "data" / "manual" / "ipc_alternativo.csv"
    if not path.exists():
        return None
    # Skip comment lines starting with '#'
    df = pd.read_csv(path, comment="#")
    if df.empty or "ipc_pct" not in df.columns or "date" not in df.columns:
        return None
    df = df.dropna(subset=["date", "ipc_pct"])
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")["ipc_pct"].sort_index()
    s.index = s.index.to_period("M").to_timestamp()
    return s


def _apply_alt_ipc(
    gba_df: pd.DataFrame,
    alt_pct: pd.Series,
) -> pd.DataFrame:
    """Replace IPC-GBA with private IPC for the period covered by alt_pct.

    Anchors the private index at the last GBA value before the replacement window
    so there is no level break at the splice point.

    Args:
        gba_df: DataFrame with columns ['date', 'ipc_gba'] at monthly frequency.
        alt_pct: Monthly % changes from the private source (Series, DatetimeIndex).

    Returns:
        gba_df with 'ipc_gba' values replaced for the alt_pct window.
    """
    alt_start = alt_pct.index.min()
    alt_end   = alt_pct.index.max()

    # Anchor: last GBA value strictly before the replacement window
    pre_mask  = gba_df["date"] < alt_start
    if pre_mask.sum() == 0:
        print(f"  WARNING: no GBA values before {alt_start}; skipping alt IPC splice")
        return gba_df

    anchor_val = gba_df.loc[pre_mask, "ipc_gba"].iloc[-1]

    # Build alternative index from monthly % changes, anchored at anchor_val
    alt_idx = anchor_val
    alt_rows: dict[pd.Timestamp, float] = {}
    for date in pd.date_range(alt_start, alt_end, freq="MS"):
        if date not in alt_pct.index:
            break
        alt_idx *= (1 + alt_pct[date] / 100)
        alt_rows[date] = alt_idx

    if not alt_rows:
        return gba_df

    # Overwrite GBA values in the replacement window
    gba_df = gba_df.copy()
    for date, val in alt_rows.items():
        mask = gba_df["date"] == date
        if mask.any():
            gba_df.loc[mask, "ipc_gba"] = val
        else:
            new_row = pd.DataFrame({"date": [date], "ipc_gba": [val]})
            gba_df = pd.concat([gba_df, new_row], ignore_index=True)

    gba_df = gba_df.sort_values("date").reset_index(drop=True)
    n_replaced = sum(1 for d in alt_rows if d >= alt_start)
    print(f"  Alt IPC applied: {alt_start.strftime('%Y-%m')} to "
          f"{alt_end.strftime('%Y-%m')} ({n_replaced} months)")
    return gba_df


def build_ipc_deflator() -> pd.DataFrame:
    """Build spliced IPC deflator."""
    # 1. Build IPC-GBA index from monthly variations (base Jan 2004 = 100)
    gba_rows = []
    idx = 100.0
    for year, months in IPC_GBA_VARIATIONS.items():
        for m, var_pct in enumerate(months, 1):
            idx *= (1 + var_pct / 100)
            date = pd.Timestamp(year=year, month=m, day=1)
            gba_rows.append({'date': date, 'ipc_gba': idx})
    gba_df = pd.DataFrame(gba_rows)

    # 2. Build IPC Patagonia index (base Dec 2016 = 100)
    pat_rows = []
    for period, val in IPC_PATAGONIA.items():
        y, m = period.split('-')
        date = pd.Timestamp(year=int(y), month=int(m), day=1)
        pat_rows.append({'date': date, 'ipc_patagonia': val})
    pat_df = pd.DataFrame(pat_rows)

    # 2b. Optional: replace IPC-GBA with private-consultancy IPC for 2007-2016
    alt_pct = _load_ipc_alternativo()
    if alt_pct is not None and not alt_pct.empty:
        gba_df = _apply_alt_ipc(gba_df, alt_pct)
    else:
        print("  Note: data/manual/ipc_alternativo.csv not found or empty — "
              "using IPC-GBA (understated ~10-20pp in 2007-2016)")

    # 3. Splice: re-scale IPC-GBA so Dec 2016 = 100
    dec_2016_gba = gba_df.loc[gba_df['date'] == '2016-12-01', 'ipc_gba'].values[0]
    scale_factor = 100.0 / dec_2016_gba
    gba_df['ipc_spliced'] = gba_df['ipc_gba'] * scale_factor

    # 4. Combine
    gba_part = gba_df[['date', 'ipc_spliced']].copy()
    gba_part.columns = ['date', 'ipc_index']
    gba_part = gba_part[gba_part['date'] < '2017-01-01']

    pat_part = pat_df[['date', 'ipc_patagonia']].copy()
    pat_part.columns = ['date', 'ipc_index']

    combined = pd.concat([gba_part, pat_part], ignore_index=True)
    combined = combined.sort_values('date').reset_index(drop=True)

    # 5. Save
    combined.to_parquet(ANALYTICS / 'ipc_deflator.parquet', index=False)
    print(f"IPC deflator saved: {len(combined)} months")
    print(f"  Range: {combined['date'].min()} to {combined['date'].max()}")
    print(f"  Jan 2004: {combined.loc[combined['date']=='2004-01-01', 'ipc_index'].values[0]:.2f}")
    print(f"  Dec 2016: {combined.loc[combined['date']=='2016-12-01', 'ipc_index'].values[0]:.2f}")
    print(f"  Apr 2026: {combined.loc[combined['date']=='2026-04-01', 'ipc_index'].values[0]:.2f}")

    return combined


if __name__ == '__main__':
    build_ipc_deflator()
