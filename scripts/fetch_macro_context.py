"""Fetch macro context variables for TDF economic analysis.

Downloads monthly series from BCRA API and FRED:
  - TC nominal ARS/USD (BCRA variable 4)
  - ITCRM: Índice de Tipo de Cambio Real Multilateral (BCRA variable 5)
  - WTI crude oil price (FRED series DCOILWTICO)

Output: data/manual/macro_context.csv
  date | tc_nominal | itcrm | wti_usd

Run manually whenever macro context needs updating (not part of the
automated monthly cycle — requires internet access and optional FRED key).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

ROOT_DIR   = Path(__file__).resolve().parents[1]
MANUAL_DIR = ROOT_DIR / "data" / "manual"

BCRA_BASE = "https://api.bcra.gob.ar/estadisticas/v2.0/datosvariable"
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

# BCRA variable IDs
BCRA_TC_NOMINAL = 4   # Tipo de cambio minorista ($ por USD)
BCRA_ITCRM      = 5   # Índice de tipo de cambio real multilateral


def _fetch_bcra(variable_id: int, start: str = "2004-01-01") -> pd.Series:
    """Fetch a BCRA time series. Returns daily Series, caller aggregates to monthly."""
    url = f"{BCRA_BASE}/{variable_id}/2004-01-01/{pd.Timestamp.today().strftime('%Y-%m-%d')}"
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if not results:
            logger.warning("BCRA variable %d returned empty results.", variable_id)
            return pd.Series(dtype=float)
        df = pd.DataFrame(results)
        df["fecha"] = pd.to_datetime(df["fecha"])
        df = df.set_index("fecha")["valor"].sort_index()
        return df.astype(float)
    except requests.RequestException as exc:
        logger.error("BCRA API error (variable %d): %s", variable_id, exc)
        return pd.Series(dtype=float)


def _fetch_fred(series_id: str, api_key: str | None = None) -> pd.Series:
    """Fetch a FRED series. Requires FRED_API_KEY env var or api_key param."""
    key = api_key or os.environ.get("FRED_API_KEY")
    if not key:
        logger.warning(
            "FRED_API_KEY not set — WTI will be skipped. "
            "Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
        )
        return pd.Series(dtype=float)

    params = {
        "series_id":        series_id,
        "api_key":          key,
        "file_type":        "json",
        "observation_start": "2004-01-01",
        "frequency":        "m",
        "aggregation_method": "avg",
    }
    try:
        resp = requests.get(FRED_BASE, params=params, timeout=30)
        resp.raise_for_status()
        observations = resp.json().get("observations", [])
        dates  = [o["date"] for o in observations]
        values = [o["value"] for o in observations]
        s = pd.Series(
            [float(v) if v != "." else float("nan") for v in values],
            index=pd.to_datetime(dates),
            name=series_id,
        )
        return s.sort_index()
    except requests.RequestException as exc:
        logger.error("FRED API error (%s): %s", series_id, exc)
        return pd.Series(dtype=float)


def build_macro_context(fred_api_key: str | None = None) -> pd.DataFrame:
    """Fetch and combine all macro context variables into a monthly DataFrame."""
    logger.info("Fetching TC nominal from BCRA...")
    tc_daily = _fetch_bcra(BCRA_TC_NOMINAL)

    logger.info("Fetching ITCRM from BCRA...")
    itcrm_daily = _fetch_bcra(BCRA_ITCRM)

    logger.info("Fetching WTI from FRED...")
    wti_monthly = _fetch_fred("DCOILWTICO", api_key=fred_api_key)

    # Aggregate daily BCRA series to monthly (end-of-month last value)
    tc_monthly   = tc_daily.resample("MS").last().rename("tc_nominal") if not tc_daily.empty else pd.Series(dtype=float, name="tc_nominal")
    itcrm_monthly = itcrm_daily.resample("MS").last().rename("itcrm")   if not itcrm_daily.empty else pd.Series(dtype=float, name="itcrm")

    frames = [s for s in [tc_monthly, itcrm_monthly, wti_monthly.rename("wti_usd")] if not s.empty]
    if not frames:
        logger.error("No data fetched — check connectivity and API keys.")
        return pd.DataFrame()

    combined = pd.concat(frames, axis=1).sort_index()
    combined.index.name = "date"
    return combined


def run(fred_api_key: str | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    MANUAL_DIR.mkdir(parents=True, exist_ok=True)

    df = build_macro_context(fred_api_key=fred_api_key)
    if df.empty:
        logger.error("macro_context.csv not saved — no data.")
        return

    out_path = MANUAL_DIR / "macro_context.csv"
    df.to_csv(out_path)
    logger.info(
        "macro_context.csv saved: %d months (%s → %s), cols=%s",
        len(df),
        df.index.min().strftime("%Y-%m"),
        df.index.max().strftime("%Y-%m"),
        list(df.columns),
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fetch macro context (TC, ITCRM, WTI)")
    parser.add_argument("--fred-key", default=None, help="FRED API key (optional, overrides env var)")
    args = parser.parse_args()
    run(fred_api_key=args.fred_key)
