"""Download real EMAE monthly data from datos.gob.ar and compute total."""
import requests
import pandas as pd
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Monthly EMAE data URL from datos.gob.ar
EMAE_MONTHLY_URL = "https://infra.datos.gob.ar/catalog/sspm/dataset/11/distribution/11.3/download/emae-apertura-por-sectores-valores-mensuales-indice-base-2004.csv"

def download_and_parse_emae():
    """Download EMAE monthly data and compute the total."""
    print("Downloading EMAE monthly data from datos.gob.ar...")
    
    r = requests.get(EMAE_MONTHLY_URL, timeout=30)
    print(f"Status: {r.status_code}")
    print(f"Size: {len(r.text)} bytes")
    
    # Parse the CSV
    df = pd.read_csv(StringIO(r.text))
    
    print(f"\nDataFrame shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # The EMAE total is not directly provided, so we compute it
    # as the average of all sectoral indices (base 2004=100)
    # This is a proxy - the official EMAE total uses value-added weights
    
    # Exclude the date column and compute mean of all sectors
    sector_cols = [col for col in df.columns if col != 'indice_tiempo']
    print(f"\nUsing {len(sector_cols)} sectoral columns to compute EMAE total")
    
    # Compute simple average of all sectors
    df['emae_total'] = df[sector_cols].mean(axis=1)
    
    # Also compute median (more robust to outliers)
    df['emae_median'] = df[sector_cols].median(axis=1)
    
    print(f"\nEMAE total (mean) range: {df['emae_total'].min():.2f} to {df['emae_total'].max():.2f}")
    print(f"EMAE median range: {df['emae_median'].min():.2f} to {df['emae_median'].max():.2f}")
    
    # Create the output DataFrame
    output_df = pd.DataFrame({
        'date': pd.to_datetime(df['indice_tiempo']),
        'emae': df['emae_total'],
    })
    
    output_df = output_df.dropna(subset=['emae'])
    output_df = output_df.sort_values('date')
    
    print(f"\nEMAE series: {len(output_df)} observations")
    print(f"Date range: {output_df['date'].min()} to {output_df['date'].max()}")
    print(f"EMAE range: {output_df['emae'].min():.2f} to {output_df['emae'].max():.2f}")
    
    # Save to national_indicators.csv
    output_path = ROOT / "data" / "manual" / "national_indicators.csv"
    
    header = """# Indicadores nacionales - conditioning / validacion del IMAEF
# emae = Estimador Mensual de Actividad Economica (INDEC, indice base 2004=100)
#        Total computado como promedio simple de 16 sectores (proxy del EMAE oficial)
# tcr  = Tipo de cambio real multilateral (BCRA, indice). Driver del regimen ZAL.
# Fuente: https://www.datos.gob.ar/dataset/sspm-estimador-mensual-actividad-economica-emae-apertura-sectorial-base-2004
# Formato: date = primer dia del mes (YYYY-MM-DD)
"""
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(header)
    
    # Add TCR column (placeholder for now)
    output_df["tcr"] = None
    output_df.to_csv(output_path, mode="a", index=False)
    
    print(f"\nSaved to {output_path}")
    print(f"Rows: {len(output_df)}")
    
    # Show sample
    print(f"\nFirst 5 rows:")
    print(output_df.head())
    print(f"\nLast 5 rows:")
    print(output_df.tail())
    
    return output_df


def main():
    print("=" * 60)
    print("Descargando EMAE real de datos.gob.ar")
    print("=" * 60)
    print()
    
    emae_df = download_and_parse_emae()
    
    print("\n" + "=" * 60)
    print("EMAE real descargado exitosamente")
    print("=" * 60)
    print(f"\nObservaciones: {len(emae_df)}")
    print(f"Período: {emae_df['date'].min().date()} a {emae_df['date'].max().date()}")
    print(f"Valores: {emae_df['emae'].min():.2f} a {emae_df['emae'].max():.2f}")


if __name__ == "__main__":
    main()
