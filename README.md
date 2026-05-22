# TDF Economic Pipeline

Integrated implementation of:
- `datos_informes_R.xlsx` (BEM/PEP/CE),
- `Modelo cierre 18abr25.xlsx` (PGB production account detail),
- IPIEC `Estadísticas Económicas` portal.

## What this pipeline delivers

- Automatic IPIEC registry discovery and metadata versioning.
- Download and hashing of all discovered IPIEC files.
- XLSX extraction without `openpyxl` (direct OOXML parser).
- Unified canonical panel with source priorities and vintages.
- PGB integration and validation controls.
- QA reports (schema, availability, overlap, consistency flags).
- Advanced analytics outputs:
  - lagged correlations,
  - Granger causality scans,    
  - VAR impulse responses (when feasible),
  - PGB structural decomposition,
  - bridge nowcasting dataset.
- Reproducible scientific notebook generation.

## Quick start

```powershell
python -m pip install -e .
python scripts\run_monthly_cycle.py
```

Main outputs:
- `data/registry/*.parquet` and `*.csv`
- `data/staged/*.parquet`
- `data/curated/series_panel.parquet`
- `data/quality/*.csv`
- `data/analytics/*.parquet`
- `data/notebooks/tdf_scientific_notebook.ipynb`

## Local source assumptions

The pipeline expects these files in repository root:
- `datos_informes_R.xlsx`
- `Modelo cierre 18abr25.xlsx`

## Notes

- PGB baseline is set to `2004Q1-2024Q4`.
- 2025 values from `Modelo cierre 18abr25.xlsx` are flagged and excluded from baseline controls.
- Formula values are read from cached cell values (no external workbook recalculation).
