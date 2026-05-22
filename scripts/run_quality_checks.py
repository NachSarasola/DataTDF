from __future__ import annotations

import pandas as pd

from tdf_pipeline.config import Paths
from tdf_pipeline.processing.qa_checks import run_data_quality_checks


def _read(path):
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception:
            return pd.read_csv(path.with_suffix(".csv"))
    return pd.DataFrame()


def _write(df, path):
    try:
        df.to_parquet(path, index=False)
    except Exception:
        pass
    df.to_csv(path.with_suffix(".csv"), index=False)


def main() -> None:
    paths = Paths()
    registry = _read(paths.registry / "ipiec_registry_latest.parquet")
    downloads = _read(paths.registry / "ipiec_download_manifest_latest.parquet")
    panel_raw = _read(paths.curated / "series_panel_raw.parquet")
    panel = _read(paths.curated / "series_panel.parquet")
    overlap = _read(paths.curated / "overlap_report.parquet")
    controls_local = _read(paths.staged / "local_controls.parquet")
    controls_ipiec = _read(paths.staged / "ipiec_controls.parquet")
    controls = pd.concat([controls_local, controls_ipiec], ignore_index=True)

    qa = run_data_quality_checks(registry, downloads, panel_raw, panel, overlap, controls)
    for name, df in qa.items():
        _write(df, paths.quality / f"{name}.parquet")
    print("QA checks completed.")


if __name__ == "__main__":
    main()

