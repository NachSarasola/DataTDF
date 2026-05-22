"""Fetch real EMAE data from the URLs provided by the user."""
import requests
import re
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def fetch_indec_emae_page():
    """Try INDEC EMAE page: https://www.indec.gob.ar/indec/web/Nivel4-Tema-3-9-48"""
    url = "https://www.indec.gob.ar/indec/web/Nivel4-Tema-3-9-48"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    
    try:
        r = requests.get(url, headers=headers, timeout=15)
        print(f"INDEC EMAE page: {r.status_code}")
        
        if r.status_code == 200:
            # Look for download links
            links = re.findall(r'href="([^"]*)"', r.text)
            print(f"All links ({len(links)}):")
            for link in links:
                if any(ext in link.lower() for ext in ['.xlsx', '.xls', '.csv', '.pdf', '.zip']):
                    print(f"  DATA: {link}")
            
            # Look for any table with data
            if '<table' in r.text:
                print("\nTable found in page")
            
            return r.text
    except Exception as e:
        print(f"INDEC error: {e}")
    
    return None


def fetch_datos_gob_ar_dataset():
    """Try datos.gob.ar dataset page for EMAE."""
    url = "https://www.datos.gob.ar/dataset/sspm-estimador-mensual-actividad-economica-emae-apertura-sectorial-base-2004"
    headers = {"User-Agent": "Mozilla/5.0"}
    
    try:
        r = requests.get(url, headers=headers, timeout=15)
        print(f"\nDatos.gob.ar dataset: {r.status_code}")
        
        if r.status_code == 200:
            # Look for download links (CSV, XLS, JSON)
            links = re.findall(r'href="([^"]*)"', r.text)
            print(f"Links found ({len(links)}):")
            for link in links:
                if any(ext in link.lower() for ext in ['.xlsx', '.xls', '.csv', '.json', 'download', 'data']):
                    print(f"  DATA: {link}")
            
            # Look for API endpoint
            if 'api' in r.text.lower():
                api_matches = re.findall(r'href="([^"]*api[^"]*)"', r.text, re.IGNORECASE)
                if api_matches:
                    print(f"\nAPI links: {api_matches[:5]}")
            
            return r.text
    except Exception as e:
        print(f"Datos.gob.ar error: {e}")
    
    return None


def try_datos_gob_ar_api():
    """Try the datos.gob.ar API with the dataset ID."""
    # The dataset ID is "sspm-estimador-mensual-actividad-economica-emae-apertura-sectorial-base-2004"
    # The API endpoint might be different
    
    base = "https://apis.datos.gob.ar/series/api/series"
    
    # Try to find the series ID from the dataset
    # The distribution might have the series ID
    catalog_url = "https://datos.gob.ar/series/api/search"
    
    try:
        # Search for EMAE series
        params = {"q": "EMAE", "limit": 10}
        r = requests.get(catalog_url, params=params, timeout=15)
        print(f"\nSearch API: {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            if 'results' in data:
                print(f"Results: {len(data['results'])}")
                for result in data['results'][:5]:
                    print(f"  - {result.get('title', 'N/A')}: {result.get('id', 'N/A')}")
                    if 'distribution' in result:
                        for dist in result['distribution'][:2]:
                            print(f"    Dist: {dist.get('downloadURL', 'N/A')}")
    except Exception as e:
        print(f"Search API error: {e}")
    
    # Try the series API directly with common IDs
    test_ids = [
        "sspm_emae",
        "emae_nacional",
        "INEMACOR",
        "148.2_INEMACOR_T_N_26",
        "148.2_INEMACOR_T_C_26",
    ]
    
    for series_id in test_ids:
        params = {"ids": series_id, "format": "csv", "start_date": "2004-01"}
        try:
            r = requests.get(base, params=params, timeout=10)
            if r.status_code == 200 and len(r.text) > 100:
                lines = r.text.strip().split("\n")
                if len(lines) > 2:
                    print(f"\nSeries {series_id}: {len(lines)} lines")
                    print(f"  Header: {lines[0]}")
                    print(f"  First: {lines[1]}")
                    return r.text
        except Exception as e:
            print(f"Series {series_id}: ERROR")
    
    return None


def fetch_emae_from_distribution():
    """Try to get EMAE from the dataset distribution."""
    # The distribution URL might be directly accessible
    # Try common patterns for datos.gob.ar distributions
    
    dist_urls = [
        "https://datos.gob.ar/series/api/series?ids=148.2_INEMACOR_T_N_26&format=csv",
        "https://datos.gob.ar/series/api/series?ids=INEMACOR&format=csv",
    ]
    
    for url in dist_urls:
        try:
            r = requests.get(url, timeout=10)
            print(f"\nDistribution: {r.status_code}")
            if r.status_code == 200 and len(r.text) > 100:
                lines = r.text.strip().split("\n")
                print(f"  Lines: {len(lines)}")
                print(f"  Header: {lines[0]}")
                if len(lines) > 1:
                    print(f"  First: {lines[1]}")
                return r.text
        except Exception as e:
            print(f"Distribution error: {e}")
    
    return None


def main():
    print("=" * 60)
    print("Buscando EMAE real de fuentes oficiales")
    print("=" * 60)
    print()
    
    print("1. INDEC EMAE page:")
    indec_html = fetch_indec_emae_page()
    print()
    
    print("2. Datos.gob.ar dataset:")
    datos_html = fetch_datos_gob_ar_dataset()
    print()
    
    print("3. Datos.gob.ar API:")
    api_data = try_datos_gob_ar_api()
    print()
    
    print("4. Distribution URLs:")
    dist_data = fetch_emae_from_distribution()
    print()
    
    if api_data or dist_data:
        print("SUCCESS: Real EMAE data obtained")
        # Parse and save
        data = api_data or dist_data
        df = pd.read_csv(io.StringIO(data))
        print(f"Shape: {df.shape}")
        print(df.head())
        print(df.tail())
    else:
        print("No se pudo obtener EMAE real de las fuentes probadas.")


if __name__ == "__main__":
    import io
    main()
