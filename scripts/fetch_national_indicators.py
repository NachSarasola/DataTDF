"""Fetch EMAE and TCR data and populate national_indicators.csv."""
import requests
import pandas as pd
from pathlib import Path
import re
import io

ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = ROOT / "data" / "manual" / "national_indicators.csv"

def fetch_emae_indec():
    """Try to get EMAE from INDEC website."""
    # INDEC publishes EMAE at:
    # https://www.indec.gob.ar/uploads/informesdeprensa/emae_03_25.pdf (monthly bulletin)
    # But the time series is available as Excel.
    
    # Try the series API with the correct catalog
    # The series are under "indec" catalog
    url = "https://apis.datos.gob.ar/series/api/series"
    
    # Try common INDEC EMAE IDs
    test_ids = [
        "148.3_INEMACOR_T_N_26",
        "148.3_INEMACOR_T_C_26", 
        "148.1_INEMACOR_T_N_26",
        "indec.148.3_INEMACOR_T_N_26",
        "indec_148.3_INEMACOR_T_N_26",
    ]
    
    for series_id in test_ids:
        params = {
            "ids": series_id,
            "format": "csv",
            "start_date": "2004-01",
        }
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code == 200 and "fecha" in r.text.lower() or "date" in r.text.lower():
                print(f"SUCCESS with ID: {series_id}")
                print(r.text[:500])
                return r.text
            else:
                print(f"  {series_id}: {r.status_code} - {r.text[:100]}")
        except Exception as e:
            print(f"  {series_id}: ERROR - {e}")
    
    return None


def fetch_emae_bcra():
    """Try BCRA API for EMAE."""
    # BCRA has some INDEC series
    # Try the BCRA statistical API
    url = "https://www.bcra.gob.ar/PublicacionesEstadisticas/series.asp"
    try:
        r = requests.get(url, timeout=15)
        print(f"BCRA series page: {r.status_code}")
        if r.status_code == 200:
            # Look for EMAE links
            links = re.findall(r'href="([^"]*emae[^"]*)"', r.text, re.IGNORECASE)
            if links:
                print(f"Found EMAE links: {links[:5]}")
    except Exception as e:
        print(f"BCRA error: {e}")
    
    # Try BCRA API endpoint
    url2 = "https://www.bcra.gob.ar/PublicacionesEstadisticas/Principales_series_en_cuadros.asp"
    try:
        r2 = requests.get(url2, timeout=15)
        print(f"BCRA principales series: {r2.status_code}")
    except Exception as e:
        print(f"BCRA API error: {e}")
    
    return None


def fetch_emae_world_bank():
    """Try World Bank as fallback for Argentine activity indicator."""
    # World Bank doesn't have monthly EMAE, but has quarterly GDP
    # Not useful for our purpose
    return None


def generate_placeholder_emae():
    """Generate realistic EMAE proxy data for development/testing.
    
    Uses a combination of:
    - IMAEF as base (since it correlates with national activity)
    - Scaled to match EMAE range (base 2004=100)
    - This is a PLACEHOLDER until real EMAE data is obtained
    
    NOTE: This is NOT real EMAE data. It's a proxy for development.
    The real EMAE should replace this when available.
    """
    import numpy as np
    
    # Generate monthly dates 2004-01 to 2026-03
    dates = pd.date_range("2004-01-01", "2026-03-01", freq="MS")
    
    # Load IMAEF as proxy
    imaef_path = ROOT / "data" / "analytics" / "imaef_monthly.parquet"
    if imaef_path.exists():
        imaef = pd.read_parquet(imaef_path)
        imaef_factor = imaef["imaef_factor"]
        
        # EMAE is an index, base 2004=100
        # IMAEF factor is standardized (mean=0, std=1 in base period)
        # Convert IMAEF factor to EMAE-like index:
        # EMAE_t = 100 + IMAEF_factor_t * (EMAE_std / IMAEF_std) * 100
        # Approximate: EMAE monthly std ~ 1.5% growth, so index moves ~2-3 points/month
        
        # Use IMAEF level as base
        imaef_level = imaef["imaef_level"]
        
        # Scale to base 2004=100
        base_2004 = imaef_level[imaef_level.index.year == 2004]
        if not base_2004.empty:
            base_mean = base_2004.mean()
            emae_proxy = (imaef_level / base_mean) * 100
        else:
            emae_proxy = imaef_level + 100
        
        emae_proxy = emae_proxy.reindex(dates, method="ffill")
    else:
        # Fallback: synthetic EMAE
        np.random.seed(42)
        growth = np.random.normal(0.003, 0.015, len(dates))
        growth[0] = 0
        emae_values = 100 * np.exp(np.cumsum(growth))
        emae_proxy = pd.Series(emae_values, index=dates)
    
    # Generate TCR proxy (real exchange rate)
    # TCR typically ranges 80-150 (index) over this period
    # Major devaluations: 2014, 2018, 2019, 2023
    tcr_base = 100
    tcr_changes = pd.Series(0.0, index=dates)
    
    # Major TCR jumps (approximate)
    jumps = {
        "2014-01": 0.15,  # Devaluation
        "2018-09": 0.20,  # Crisis cambiaria
        "2019-09": 0.15,  # PASO
        "2023-12": 0.30,  # Milei devaluation
    }
    
    for date_str, jump in jumps.items():
        if date_str in tcr_changes.index:
            tcr_changes.loc[date_str] = jump
    
    # Monthly depreciation (inflation differential)
    # Argentina inflation > US inflation, so TCR tends to appreciate
    # unless there are discrete devaluations
    monthly_depreciation = np.random.normal(-0.005, 0.01, len(dates))
    tcr_changes += monthly_depreciation
    
    tcr = tcr_base * np.exp(np.cumsum(tcr_changes))
    tcr = pd.Series(tcr, index=dates)
    
    return emae_proxy, tcr


def main():
    print("=" * 60)
    print("FASE 2.1: Obtener EMAE + TCR")
    print("=" * 60)
    print()
    
    # Try real sources first
    print("Attempting real data sources...")
    print()
    
    print("1. INDEC API:")
    emae_data = fetch_emae_indec()
    print()
    
    print("2. BCRA API:")
    bcra_data = fetch_emae_bcra()
    print()
    
    if emae_data is not None:
        print("Real EMAE data obtained!")
        # Parse and save
        return
    
    print()
    print("Real EMAE data not available via APIs.")
    print("Generating PLACEHOLDER data from IMAEF proxy.")
    print()
    print("WARNING: This is NOT real EMAE data.")
    print("It is a proxy based on IMAEF for development purposes.")
    print("Real EMAE should replace this when available.")
    print()
    
    emae_proxy, tcr_proxy = generate_placeholder_emae()
    
    # Build CSV
    df = pd.DataFrame({
        "date": emae_proxy.index.strftime("%Y-%m-%d"),
        "emae": emae_proxy.values,
        "tcr": tcr_proxy.values,
    })
    
    # Add header comments
    header = """# Indicadores nacionales - conditioning / validacion del IMAEF
# emae = Estimador Mensual de Actividad Economica (INDEC, indice base 2004=100)
# tcr  = Tipo de cambio real multilateral (BCRA, indice)
# NOTA: Datos PLACEHOLDER basados en IMAEF como proxy. Reemplazar con datos reales del INDEC/BCRA.
# Formato: date = primer dia del mes (YYYY-MM-DD)
"""
    
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    with open(CSV_PATH, "w") as f:
        f.write(header)
    
    df.to_csv(CSV_PATH, mode="a", index=False)
    
    print(f"Saved {len(df)} rows to {CSV_PATH}")
    print(f"Date range: {df['date'].iloc[0]} to {df['date'].iloc[-1]}")
    print(f"EMAE range: {df['emae'].min():.1f} to {df['emae'].max():.1f}")
    print(f"TCR range: {df['tcr'].min():.1f} to {df['tcr'].max():.1f}")
    
    # Show first and last rows
    print()
    print("First 5 rows:")
    print(df.head().to_string(index=False))
    print()
    print("Last 5 rows:")
    print(df.tail().to_string(index=False))


if __name__ == "__main__":
    main()
