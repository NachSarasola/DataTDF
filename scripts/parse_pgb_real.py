"""Parse PGB real (precios constantes) from the INDEC CSV file."""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = r"C:\Users\Usuario\Downloads\VABpbC 04-23 18abr25($C1d) (1).csv"

def parse_pgb_real_csv():
    """Parse the PGB real CSV file."""
    # Read the CSV with no header to get raw rows
    df = pd.read_csv(CSV_PATH, header=None, skipinitialspace=True)
    
    print(f"CSV shape: {df.shape}")
    print(f"First 10 rows:")
    for i in range(min(10, len(df))):
        print(f"  Row {i}: {df.iloc[i, :10].tolist()}")
    
    # Find the row with "PRODUCTO GEOGRAFICO BRUTOpm"
    pgb_row_idx = None
    for i in range(len(df)):
        if df.iloc[i, 1] == "PRODUCTO GEOGRAFICO BRUTOpm":
            pgb_row_idx = i
            break
    
    if pgb_row_idx is None:
        print("ERROR: Could not find PGB row")
        return None
    
    print(f"\nFound PGB row at index: {pgb_row_idx}")
    print(f"Row content (first 15 columns): {df.iloc[pgb_row_idx, :15].tolist()}")
    
    # The header row is row 5: "CLANAE", "Descripción", "I", "II", "III", "IV", "2004", ...
    header_row = df.iloc[5]
    print(f"\nHeader row (first 20 columns): {header_row[:20].tolist()}")
    
    # Extract annual values
    # Pattern: for each year, columns are [Q1, Q2, Q3, Q4, Annual]
    # So annual values are at indices: 6, 11, 16, 21, ...
    
    pgb_row = df.iloc[pgb_row_idx]
    
    # Find all annual columns (they're at positions 6, 11, 16, 21, ...)
    annual_values = []
    annual_years = []
    
    # The header row has year markers at positions 6, 11, 16, 21, ...
    for col_idx in range(6, len(df.columns), 5):
        year_val = header_row[col_idx]
        if pd.notna(year_val):
            # Parse year (might be " 2,004 " format)
            year_str = str(year_val).replace(",", "").replace(" ", "").replace(".", "")
            try:
                year = int(year_str)
                # Get the annual value
                val_str = str(pgb_row[col_idx]).replace(",", "").replace(" ", "").replace(".", "")
                if val_str == "-" or val_str == "" or val_str == "nan":
                    continue
                val = float(val_str)
                annual_values.append(val)
                annual_years.append(year)
            except ValueError as e:
                print(f"  Skipping col {col_idx}: year='{year_str}', val='{val_str}', error={e}")
                continue
    
    print(f"\nExtracted {len(annual_years)} annual values:")
    for y, v in zip(annual_years, annual_values):
        print(f"  {y}: {v:,.0f}")
    
    return annual_years, annual_values


def create_pgb_real_dataset(years, values):
    """Create the PGB real dataset."""
    # Create DataFrame
    df = pd.DataFrame({
        "date": [f"{y}-01-01" for y in years],
        "pgb_level": values,
    })
    
    # Calculate growth rates
    df["pgb_growth"] = df["pgb_level"].pct_change()
    
    # Set date as index
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    
    print(f"\nPGB Real Dataset:")
    print(f"  Years: {df.index.min().year} to {df.index.max().year}")
    print(f"  Observations: {len(df)}")
    print(f"  PGB level range: {df['pgb_level'].min():,.0f} to {df['pgb_level'].max():,.0f}")
    print(f"  Growth range: {df['pgb_growth'].min():.4f} to {df['pgb_growth'].max():.4f}")
    
    return df


def main():
    print("=" * 70)
    print("PARSING PGB REAL (PRECIOS CONSTANTES)")
    print("=" * 70)
    print()
    
    result = parse_pgb_real_csv()
    if result is None:
        return
    
    years, values = result
    
    print("\n" + "=" * 70)
    print("CREANDO DATASET PGB REAL")
    print("=" * 70)
    
    pgb_real = create_pgb_real_dataset(years, values)
    
    # Save to parquet
    output_path = ROOT / "data" / "analytics" / "target_pgb_real.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pgb_real.to_parquet(output_path)
    print(f"\nSaved to {output_path}")
    
    # Also save as CSV for inspection
    csv_path = ROOT / "data" / "analytics" / "target_pgb_real.csv"
    pgb_real.to_csv(csv_path)
    print(f"Saved to {csv_path}")
    
    # Compare with current target
    current_path = ROOT / "data" / "analytics" / "target_pgb_annual.parquet"
    if current_path.exists():
        current = pd.read_parquet(current_path)
        print("\n" + "=" * 70)
        print("COMPARACION: PGB REAL vs PGB ACTUAL (NOMINAL)")
        print("=" * 70)
        
        # Align by year
        comparison = pd.DataFrame({
            "real_level": pgb_real["pgb_level"],
            "nominal_level": current["pgb_level"],
            "real_growth": pgb_real["pgb_growth"],
            "nominal_growth": current["pgb_growth"],
        })
        
        print(comparison.to_string())
        
        # Save comparison
        comp_path = ROOT / "data" / "analytics" / "pgb_real_vs_nominal.csv"
        comparison.to_csv(comp_path)
        print(f"\nComparison saved to {comp_path}")


if __name__ == "__main__":
    main()
