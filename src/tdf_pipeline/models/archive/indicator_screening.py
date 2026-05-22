"""Dynamic indicator screening for DFM.

Before fitting the DFM, screen out indicators that contribute little
informational content to the factor structure. This improves estimation
precision and reduces noise in the latent factors.

Screening criteria:
1. R² of factor loading < min_r2: indicator not explained by its assigned factor
2. |correlation| with assigned factor < min_corr: weak relationship
3. Coverage < min_coverage_pct: too many missing values

Indicators that fail all criteria are excluded from the DFM panel.

Reference:
    Stock & Watson (2002), "Macroeconomic Forecasting Using Diffusion Indexes"
    Bai & Ng (2002), "Determining the Number of Factors in Approximate Factor Models"
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT_DIR / "data" / "analytics"


def _compute_factor_r2(
    indicators: pd.DataFrame,
    factors: pd.DataFrame,
    label_to_block: dict[str, str],
    block_to_factor: dict[str, str],
) -> dict[str, float]:
    """Compute R² of each indicator against its assigned factor."""
    r2_values = {}
    for col in indicators.columns:
        block = label_to_block.get(col)
        if block is None:
            r2_values[col] = 0.0
            continue
        factor_col = block_to_factor.get(block)
        if factor_col is None or factor_col not in factors.columns:
            r2_values[col] = 0.0
            continue

        y = indicators[col].dropna()
        x = factors[factor_col].dropna()
        common = y.index.intersection(x.index)
        if len(common) < 12:
            r2_values[col] = 0.0
            continue

        y_aligned = y.loc[common]
        x_aligned = x.loc[common]

        corr = y_aligned.corr(x_aligned)
        r2_values[col] = corr ** 2 if not np.isnan(corr) else 0.0

    return r2_values


def screen_indicators(
    indicators: pd.DataFrame,
    meta: pd.DataFrame,
    min_r2: float = 0.02,
    min_corr: float = 0.08,
    min_coverage_pct: float = 0.30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Screen indicators for DFM inclusion.

    Args:
        indicators: Monthly indicator panel.
        meta: DataFrame with columns [label, block].
        min_r2: Minimum R² against assigned factor.
        min_corr: Minimum absolute correlation with assigned factor.
        min_coverage_pct: Minimum fraction of non-missing observations.

    Returns:
        screened: Panel with low-information indicators removed.
        screen_report: DataFrame with screening results per indicator.
    """
    label_to_block = dict(zip(meta["label"], meta["block"]))
    n_months = len(indicators)

    coverage = indicators.notna().mean()

    pca_temp = PCA(n_components=min(3, indicators.shape[1]))
    filled = indicators.fillna(indicators.mean())
    std = (filled - filled.mean()) / filled.std().replace(0, 1)
    pca_temp.fit(std)

    temp_factors = pd.DataFrame(
        pca_temp.transform(std)[:, :3],
        index=indicators.index,
        columns=["temp_f1", "temp_f2", "temp_f3"],
    )

    block_to_factor = {
        "demanda_interna": "temp_f1",
        "turismo": "temp_f2",
        "industria_hidrocarburos": "temp_f3",
    }

    r2_values = _compute_factor_r2(indicators, temp_factors, label_to_block, block_to_factor)

    corr_values = {}
    for col in indicators.columns:
        block = label_to_block.get(col)
        if block is None:
            corr_values[col] = 0.0
            continue
        factor_col = block_to_factor.get(block)
        if factor_col is None or factor_col not in temp_factors.columns:
            corr_values[col] = 0.0
            continue
        y = indicators[col].dropna()
        x = temp_factors[factor_col].dropna()
        common = y.index.intersection(x.index)
        if len(common) < 12:
            corr_values[col] = 0.0
            continue
        c = y.loc[common].corr(x.loc[common])
        corr_values[col] = abs(c) if not np.isnan(c) else 0.0

    rows = []
    keep = []
    for col in indicators.columns:
        r2 = r2_values.get(col, 0.0)
        corr = corr_values.get(col, 0.0)
        cov = float(coverage.get(col, 0.0))

        passes_r2 = r2 >= min_r2
        passes_corr = corr >= min_corr
        passes_coverage = cov >= min_coverage_pct

        excluded = (not passes_r2 and not passes_corr) or not passes_coverage
        reasons = []
        if not passes_r2:
            reasons.append(f"r2={r2:.3f}<{min_r2}")
        if not passes_corr:
            reasons.append(f"corr={corr:.3f}<{min_corr}")
        if not passes_coverage:
            reasons.append(f"coverage={cov:.1%}<{min_coverage_pct:.0%}")

        rows.append({
            "indicator": col,
            "block": label_to_block.get(col, "unknown"),
            "r2": r2,
            "abs_corr": corr,
            "coverage": cov,
            "excluded": excluded,
            "reason": "; ".join(reasons) if excluded else "",
        })

        if not excluded:
            keep.append(col)

    screen_report = pd.DataFrame(rows)
    screened = indicators[keep].copy()

    n_excluded = screen_report["excluded"].sum()
    logger.info(
        f"Screening: {len(keep)}/{len(indicators.columns)} indicators kept, "
        f"{n_excluded} excluded"
    )
    if n_excluded > 0:
        excluded_list = screen_report[screen_report["excluded"]][["indicator", "reason"]]
        for _, row in excluded_list.iterrows():
            logger.info(f"  Excluded: {row['indicator']} ({row['reason']})")

    return screened, screen_report


def run() -> None:
    """Run indicator screening on the modeling dataset."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators_path = ANALYTICS / "indicators_m.parquet"
    meta_path = ANALYTICS / "modeling_transforms.csv"

    if not indicators_path.exists() or not meta_path.exists():
        logger.error("Required files not found. Run build_modeling_dataset first.")
        return

    indicators = pd.read_parquet(indicators_path)
    meta = pd.read_csv(meta_path)

    logger.info(f"Panel: {indicators.shape[1]} indicators, {indicators.shape[0]} months")

    screened, report = screen_indicators(indicators, meta)

    screened.to_parquet(ANALYTICS / "indicators_m_screened.parquet")
    report.to_csv(ANALYTICS / "indicator_screening_report.csv", index=False)

    logger.info(f"Saved screened panel ({screened.shape[1]} indicators) and report")


if __name__ == "__main__":
    run()
