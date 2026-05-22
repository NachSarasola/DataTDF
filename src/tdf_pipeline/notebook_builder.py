"""Scientific notebook builder with all ML models."""
from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_scientific_notebook(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# TDF Scientific Notebook\n\n"
            "Integrated analysis: BEM/PEP/CE + PGB + IPIEC + ML Nowcasting."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "from pathlib import Path\n"
            "ROOT = Path('.').resolve()\n"
            "curated = ROOT / 'data' / 'curated'\n"
            "analytics = ROOT / 'data' / 'analytics'\n"
            "quality = ROOT / 'data' / 'quality'\n"
            "print('Data paths ready')"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 1. Panel Coverage"))
    cells.append(
        nbf.v4.new_code_cell(
            "coverage = pd.read_csv(curated / 'series_coverage.csv')\n"
            "coverage.head(10)"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 2. Lagged Correlations"))
    cells.append(
        nbf.v4.new_code_cell(
            "corr = pd.read_csv(analytics / 'lagged_correlations.csv')\n"
            "corr.sort_values('corr_abs', ascending=False).head(20)"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 3. Granger Causality"))
    cells.append(
        nbf.v4.new_code_cell(
            "gr = pd.read_csv(analytics / 'granger_scan.csv')\n"
            "gr.sort_values('best_pvalue', ascending=True).head(20)"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 4. PGB Validation"))
    cells.append(
        nbf.v4.new_code_cell(
            "pgb_val = pd.read_csv(analytics / 'pgb_annual_validation.csv')\n"
            "pgb_val"
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "if not pgb_val.empty:\n"
            "    fig, ax = plt.subplots(figsize=(10,4))\n"
            "    ax.plot(pgb_val['year'], pgb_val['local_modelo_value'], label='Modelo cierre')\n"
            "    ax.plot(pgb_val['year'], pgb_val['ipiec_value'], label='IPIEC')\n"
            "    ax.set_title('PGB validation: local vs IPIEC')\n"
            "    ax.legend()\n"
            "    plt.show()"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 5. Sector Contributions"))
    cells.append(
        nbf.v4.new_code_cell(
            "sector_stats = pd.read_csv(analytics / 'sector_stats.csv')\n"
            "sector_stats.sort_values('mean_contribution_pct', ascending=False).head(20)"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 6. Bridge Nowcasting"))
    cells.append(
        nbf.v4.new_code_cell(
            "from tdf_pipeline.models.bridge import fit_bridge\n"
            "indicators = pd.read_parquet(analytics / 'indicators_m.parquet')\n"
            "target_q = pd.read_parquet(analytics / 'target_vabk_q.parquet')\n"
            "result = fit_bridge(target_q, indicators)\n"
            "print(f\"Bridge R²={result['r2']:.3f}, predictors={result['predictors']}\")"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 7. ML Models: LASSO / Elastic Net"))
    cells.append(
        nbf.v4.new_code_cell(
            "# TODO: Implement regularized models (LASSO, ElasticNet)\n"
            "# from sklearn.linear_model import Lasso, ElasticNet\n"
            "# Fit models and compare feature selection"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 8. ML Models: Random Forest / XGBoost"))
    cells.append(
        nbf.v4.new_code_cell(
            "# TODO: Implement tree ensembles (RandomForest, XGBoost)\n"
            "# from sklearn.ensemble import RandomForestRegressor\n"
            "# import xgboost as xgb\n"
            "# Fit tree ensembles and inspect feature importance"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 9. Dynamic Factor Model"))
    cells.append(
        nbf.v4.new_code_cell(
            "from tdf_pipeline.models.dfm_mixed_freq import fit_dfm_blocks, extract_factors\n"
            "indicators = pd.read_parquet(analytics / 'indicators_m.parquet')\n"
            "target_q = pd.read_parquet(analytics / 'target_vabk_q.parquet')\n"
            "# Estimate factors and nowcast PGB"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 10. Ensemble Predictions"))
    cells.append(
        nbf.v4.new_code_cell(
            "# TODO: Implement ensemble combining DFM + Bridge + RW predictions\n"
            "# Weighted average or stacking approach\n"
            "# Combine all model predictions"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 11. QA Summary"))
    cells.append(
        nbf.v4.new_code_cell(
            "qa = pd.read_csv(quality / 'registry_summary.csv')\n"
            "qa"
        )
    )

    nb["cells"] = cells
    with output_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
