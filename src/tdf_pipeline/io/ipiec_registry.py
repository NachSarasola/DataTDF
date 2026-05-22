from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
import re
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from tdf_pipeline.config import (
    IPIEC_CATALOG_PDF_URL,
    IPIEC_CST_METHOD_URL,
    IPIEC_PGB_METHOD_URL,
    IPIEC_PORTAL_URL,
)


DATASET_CODE_RE = re.compile(r"(\d{2}_\d_\d{2}|\d{2}_\d{2}_\d{2}|\d{2}_\d_\d{2})")


@dataclass
class IpiecRegistryBuilder:
    portal_url: str = IPIEC_PORTAL_URL
    timeout_seconds: int = 30

    def build(self, snapshot_date: date | None = None) -> pd.DataFrame:
        snapshot = snapshot_date or date.today().replace(day=1)
        html = requests.get(self.portal_url, timeout=self.timeout_seconds).text
        soup = BeautifulSoup(html, "html.parser")

        metadata_by_code = self._extract_metadata_by_code(soup)
        rows: list[dict[str, Any]] = []

        for anchor in soup.find_all("a"):
            href = (anchor.get("href") or "").strip()
            if "wp-content/uploads" not in href:
                continue
            filename = href.split("/")[-1]
            dataset_code = self._extract_dataset_code(filename)
            metadata = metadata_by_code.get(dataset_code, {})
            published_year, published_month = self._extract_publish_period(href)
            headers = self._head_metadata(href)

            methodology_ref = self._infer_methodology_ref(dataset_code, filename)
            rows.append(
                {
                    "source_date": snapshot.isoformat(),
                    "portal_url": self.portal_url,
                    "source_dataset": dataset_code,
                    "title": metadata.get("title", filename),
                    "area_tematica": metadata.get("area_tematica", ""),
                    "tema": metadata.get("tema", ""),
                    "subtema": metadata.get("subtema", ""),
                    "year_from": metadata.get("year_from", ""),
                    "year_to": metadata.get("year_to", ""),
                    "url": href,
                    "filename": filename,
                    "published_year": published_year,
                    "published_month": published_month,
                    "content_type": headers.get("content_type", ""),
                    "content_length": headers.get("content_length", ""),
                    "last_modified": headers.get("last_modified", ""),
                    "url_sha256": sha256(href.encode("utf-8")).hexdigest(),
                    "methodology_ref": methodology_ref,
                }
            )

        # Add known methodology and catalog documents explicitly.
        for fixed_url, fixed_dataset, fixed_title in [
            (IPIEC_CATALOG_PDF_URL, "ipiec_catalog_pdf", "IPIEC bank content catalog"),
            (IPIEC_PGB_METHOD_URL, "ipiec_pgb_method", "PGB methodological manual"),
            (IPIEC_CST_METHOD_URL, "ipiec_cst_method", "CST methodological manual"),
        ]:
            headers = self._head_metadata(fixed_url)
            py, pm = self._extract_publish_period(fixed_url)
            rows.append(
                {
                    "source_date": snapshot.isoformat(),
                    "portal_url": self.portal_url,
                    "source_dataset": fixed_dataset,
                    "title": fixed_title,
                    "area_tematica": "",
                    "tema": "",
                    "subtema": "",
                    "year_from": "",
                    "year_to": "",
                    "url": fixed_url,
                    "filename": fixed_url.split("/")[-1],
                    "published_year": py,
                    "published_month": pm,
                    "content_type": headers.get("content_type", ""),
                    "content_length": headers.get("content_length", ""),
                    "last_modified": headers.get("last_modified", ""),
                    "url_sha256": sha256(fixed_url.encode("utf-8")).hexdigest(),
                    "methodology_ref": fixed_url,
                }
            )

        df = pd.DataFrame(rows).drop_duplicates(subset=["url"]).reset_index(drop=True)
        df["source_family"] = "ipiec_portal"
        df["source_priority"] = 300
        df["domain_group"] = df["source_dataset"].apply(self._infer_domain_group)
        return df.sort_values(["domain_group", "source_dataset", "filename"]).reset_index(drop=True)

    def _extract_dataset_code(self, filename: str) -> str:
        match = DATASET_CODE_RE.search(filename)
        if match:
            return match.group(1).replace("__", "_")
        stem = Path(filename).stem.lower()
        return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")

    def _extract_publish_period(self, url: str) -> tuple[str, str]:
        match = re.search(r"/uploads/(\d{4})/(\d{2})/", url)
        if not match:
            return "", ""
        return match.group(1), match.group(2)

    def _head_metadata(self, url: str) -> dict[str, str]:
        try:
            response = requests.head(url, allow_redirects=True, timeout=self.timeout_seconds)
            if response.status_code >= 400:
                raise RuntimeError("HEAD failed")
            return {
                "content_type": response.headers.get("Content-Type", ""),
                "content_length": response.headers.get("Content-Length", ""),
                "last_modified": response.headers.get("Last-Modified", ""),
            }
        except Exception:
            try:
                response = requests.get(url, stream=True, allow_redirects=True, timeout=self.timeout_seconds)
                return {
                    "content_type": response.headers.get("Content-Type", ""),
                    "content_length": response.headers.get("Content-Length", ""),
                    "last_modified": response.headers.get("Last-Modified", ""),
                }
            except Exception:
                return {"content_type": "", "content_length": "", "last_modified": ""}

    def _extract_metadata_by_code(self, soup: BeautifulSoup) -> dict[str, dict[str, str]]:
        text = soup.get_text("\n")
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
        lines = [line for line in lines if line]

        code_line_re = re.compile(r"^(\d{2}_\d_?\d?_\d{2}|\d{2}_\d_\d{2}|\d{2}_\d{2}_\d{2})")
        result: dict[str, dict[str, str]] = {}

        indices: list[tuple[int, str]] = []
        for idx, line in enumerate(lines):
            code_match = DATASET_CODE_RE.search(line)
            if code_match and line.startswith(code_match.group(1)):
                indices.append((idx, code_match.group(1)))

        for idx, (line_idx, code) in enumerate(indices):
            end_idx = indices[idx + 1][0] if idx + 1 < len(indices) else len(lines)
            segment = lines[line_idx:end_idx]
            if not segment:
                continue
            title = segment[0]
            area = self._first_match(segment, r"Área Temática\s*:\s*(.+)")
            tema = self._first_match(segment, r"Tema\s*:\s*(.+)")
            subtema = self._first_match(segment, r"Sub[Tt]ema\s*:\s*(.+)")
            year_from = self._first_match(segment, r"(Año Desde|Desde)\s*:\s*(.+)")
            year_to = self._first_match(segment, r"(Año Hasta|Hasta)\s*:\s*(.+)")

            result[code] = {
                "title": title,
                "area_tematica": area,
                "tema": tema,
                "subtema": subtema,
                "year_from": year_from,
                "year_to": year_to,
            }
        return result

    def _first_match(self, lines: list[str], pattern: str) -> str:
        regex = re.compile(pattern)
        for line in lines:
            match = regex.search(line)
            if match:
                if match.lastindex and match.lastindex >= 2:
                    return match.group(2).strip()
                if match.lastindex and match.lastindex >= 1:
                    return match.group(1).strip()
        return ""

    def _infer_methodology_ref(self, dataset_code: str, filename: str) -> str:
        code = dataset_code or ""
        if code.startswith("13_1_") or code.startswith("02_1_") or code.startswith("02_01_"):
            return IPIEC_PGB_METHOD_URL
        if code.startswith("16_4_"):
            return IPIEC_CST_METHOD_URL
        return ""

    def _infer_domain_group(self, dataset_code: str) -> str:
        if dataset_code.startswith(("13_1_", "02_1_", "02_01_")):
            return "pgb"
        if dataset_code.startswith("13_2_"):
            return "finanzas_publicas"
        if dataset_code.startswith("13_3_"):
            return "comercio_exterior"
        if dataset_code.startswith("14_"):
            return "sector_real"
        if dataset_code.startswith("15_"):
            return "energia"
        if dataset_code.startswith("16_"):
            return "turismo"
        if dataset_code.startswith("17_"):
            return "ipc"
        if dataset_code.startswith("18_"):
            return "empresas"
        if dataset_code.startswith("21_"):
            return "ingresos_laborales"
        if "method" in dataset_code or "catalog" in dataset_code:
            return "metodologia"
        return "otros"

