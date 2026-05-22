from __future__ import annotations

import logging
from datetime import date

from tdf_pipeline.config import Paths
from tdf_pipeline.notebook_builder import build_scientific_notebook
from tdf_pipeline.processing.pipeline_runner import run_monthly_pipeline
from tdf_pipeline.processing.extract_pgb_sectoral import run as run_pgb_sectoral
from tdf_pipeline.processing.build_modeling_dataset import run as build_dataset
from tdf_pipeline.models.dfm_mixed_freq import run as run_dfm
from tdf_pipeline.analysis.tourism_spillover import run as run_spillover
from tdf_pipeline.validation.block_validation import run as run_block_validation
from tdf_pipeline.validation.factor_selection import run as run_factor_selection
from tdf_pipeline.validation.model_validation import run as run_validation
from tdf_pipeline.analytics.diffusion_index import run as run_diffusion
from tdf_pipeline.analytics.tourism_channels import run as run_tourism_channels
from tdf_pipeline.reporting.boletin import generate_html_boletin


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = Paths()
    snap  = date.today().replace(day=1)

    # Pasos 1-6: ingestión, extracción, armonización, QA, analytics base
    run_monthly_pipeline(paths=paths, snapshot_date=snap)

    # Paso 7a: extraer PGB anual (13_1_09) y pesos sectoriales (13_1_11)
    run_pgb_sectoral()

    # Paso 7b: construir dataset de modelado (indicadores transformados)
    build_dataset()

    # Paso 7c: Bai-Ng criteria — diagnóstico, k=3 es supuesto de diseño no hallazgo empírico
    try:
        run_factor_selection()
    except Exception as e:
        logging.warning("Factor selection (Bai-Ng) skipped: %s", e)

    # Paso 8: DFM mensual → IMAEF (contexto histórico). Bridge anual/trimestral = solo diagnóstico.
    run_dfm()

    # Paso 8b: block validation — diagnóstico de asignación indicador↔factor
    try:
        run_block_validation()
    except Exception as e:
        logging.warning("Block validation skipped: %s", e)

    # Paso 8c: Índice de Difusión Sectorial — output primario del pipeline
    try:
        run_diffusion()
    except Exception as e:
        logging.warning("Diffusion index skipped: %s", e)

    # Paso 9: spillover turismo → demanda interna (diagnóstico, justifica pesos híbridos)
    try:
        run_spillover()
    except Exception as e:
        logging.warning("Tourism spillover analysis skipped: %s", e)

    # Paso 9b: canales de transmisión turismo→comercio y FX→turismo
    try:
        run_tourism_channels()
    except Exception as e:
        logging.warning("Tourism channels skipped: %s", e)

    # Paso 10: validación empírica integral del DFM (diagnóstico)
    try:
        run_validation()
    except Exception as e:
        logging.warning("Model validation skipped: %s", e)

    # Paso 11: boletín HTML autocontenido — output externo mensual
    try:
        generate_html_boletin()
    except Exception as e:
        logging.warning("HTML bulletin generation skipped: %s", e)

    # Paso 12: notebook científico
    build_scientific_notebook(paths.notebooks / "tdf_scientific_notebook.ipynb")

    print("Ciclo mensual completado.")


if __name__ == "__main__":
    main()
