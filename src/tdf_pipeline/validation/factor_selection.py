"""Bai-Ng (2002) criteria for determining the number of factors.

Reference: Bai, J. & Ng, S. (2002). "Determining the Number of Factors in
Approximate Factor Models." Econometrica, 70(1), 191-221.

Implements IC_p1, IC_p2, IC_p3 and PC_p1, PC_p2, PC_p3 criteria.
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


def _gcp(N: int, T: int, k: int) -> float:
    """Growth rate penalty function for Bai-Ng criteria."""
    return (N + T - k) / (N * T) * np.log(N * T / (N + T))


def _compute_eigenvalues(X: pd.DataFrame, max_factors: int = 10) -> np.ndarray:
    """Compute eigenvalues of the covariance matrix of X."""
    X_filled = X.fillna(X.mean())
    X_std = (X_filled - X_filled.mean()) / X_filled.std()
    pca = PCA(n_components=min(max_factors, X_std.shape[1]))
    pca.fit(X_std)
    return pca.explained_variance_


def bai_ng_criteria(
    indicators: pd.DataFrame,
    max_factors: int = 10,
) -> pd.DataFrame:
    """Compute Bai-Ng (2002) information criteria for k=1..max_factors.

    Args:
        indicators: Monthly indicator panel (N x T).
        max_factors: Maximum number of factors to evaluate.

    Returns:
        DataFrame with IC and PC criteria for each k.
    """
    X = indicators.copy()
    N, T = X.shape

    # Fill missing with column mean for PCA
    X_filled = X.fillna(X.mean())
    X_std = (X_filled - X_filled.mean()) / X_filled.std()

    # Compute cumulative variance explained for each k
    pca_full = PCA(n_components=min(max_factors, N, T))
    pca_full.fit(X_std)
    eigenvalues = pca_full.explained_variance_
    total_var = X_std.var().sum()

    rows = []
    for k in range(1, max_factors + 1):
        # Residual variance after extracting k factors
        V_k = eigenvalues[k:].sum() if k < len(eigenvalues) else 1e-10
        sigma_sq_k = max(V_k / (N * T), 1e-10)  # Avoid log(0)

        # Penalty functions
        gcp = _gcp(N, T, k)
        penalty_p1 = gcp
        penalty_p2 = gcp * min(N, T) / np.log(min(N, T))
        penalty_p3 = gcp * np.log(min(N, T)) / min(N, T)

        # IC criteria
        ic_p1 = np.log(sigma_sq_k) + k * penalty_p1
        ic_p2 = np.log(sigma_sq_k) + k * penalty_p2
        ic_p3 = np.log(sigma_sq_k) + k * penalty_p3

        # PC criteria
        pc_p1 = sigma_sq_k + k * penalty_p1 * sigma_sq_k
        pc_p2 = sigma_sq_k + k * penalty_p2 * sigma_sq_k
        pc_p3 = sigma_sq_k + k * penalty_p3 * sigma_sq_k

        # Variance explained — denominator is TOTAL panel variance, not the
        # sum of the (truncated) top components. eigenvalues.sum() only covers
        # the first min(max_factors, N, T) components and inflates the ratio.
        var_explained = eigenvalues[:k].sum() / total_var * 100

        rows.append({
            "k": k,
            "ic_p1": ic_p1,
            "ic_p2": ic_p2,
            "ic_p3": ic_p3,
            "pc_p1": pc_p1,
            "pc_p2": pc_p2,
            "pc_p3": pc_p3,
            "variance_explained_pct": var_explained,
            "eigenvalue_k": eigenvalues[k - 1] if k <= len(eigenvalues) else np.nan,
        })

    df = pd.DataFrame(rows)

    # Find optimal k for each criterion
    for col in ["ic_p1", "ic_p2", "ic_p3", "pc_p1", "pc_p2", "pc_p3"]:
        optimal_k = df.loc[df[col].idxmin(), "k"]
        logger.info(f"Optimal k ({col}): {int(optimal_k)}")

    return df


def run() -> pd.DataFrame:
    """Run factor selection analysis."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    indicators_path = ANALYTICS / "indicators_m.parquet"
    if not indicators_path.exists():
        logger.error("indicators_m.parquet not found. Run build_modeling_dataset first.")
        return pd.DataFrame()

    indicators = pd.read_parquet(indicators_path)
    logger.info(f"Panel: {indicators.shape[1]} series, {indicators.shape[0]} months")

    df = bai_ng_criteria(indicators, max_factors=10)
    df.to_csv(ANALYTICS / "factor_selection.csv", index=False)
    logger.info(f"Saved factor selection results to {ANALYTICS / 'factor_selection.csv'}")

    return df


if __name__ == "__main__":
    run()
