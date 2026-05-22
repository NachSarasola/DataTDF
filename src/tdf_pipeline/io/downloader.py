from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
import requests


def download_ipiec_files(
    registry_df: pd.DataFrame,
    output_dir: Path,
    timeout_seconds: int = 60,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for _, rec in registry_df.iterrows():
        url = str(rec["url"])
        filename = str(rec["filename"])
        source_dataset = str(rec["source_dataset"])
        dataset_dir = output_dir / source_dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        file_path = dataset_dir / filename

        status = "skipped"
        file_hash = ""
        n_bytes = 0
        error_message = ""
        try:
            if not file_path.exists():
                response = requests.get(url, timeout=timeout_seconds)
                response.raise_for_status()
                file_path.write_bytes(response.content)
                status = "downloaded"
            else:
                status = "existing"

            raw = file_path.read_bytes()
            file_hash = sha256(raw).hexdigest()
            n_bytes = len(raw)
        except Exception as exc:
            status = "error"
            error_message = str(exc)

        rows.append(
            {
                "source_dataset": source_dataset,
                "url": url,
                "filename": filename,
                "local_path": str(file_path),
                "download_status": status,
                "file_sha256": file_hash,
                "file_size_bytes": n_bytes,
                "download_error": error_message,
            }
        )
    return pd.DataFrame(rows)

