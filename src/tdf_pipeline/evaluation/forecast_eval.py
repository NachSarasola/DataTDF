"""Out-of-sample forecast evaluation with expanding window.

Implements pseudo-real-time validation as used by central banks.

References:
    Diebold & Mariano (1995), "Comparing Predictive Accuracy".
    Clark & West (2007), "Approximately Normal Tests for Equal Predictive Accuracy".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def expanding_window_splits(
    y: pd.Series,
    min_train: int = 8,
    test_size: int = 2,
) -> list[tuple[pd.Series, pd.Series]]:
    """Generate expanding window train/test splits."""
    splits = []
    n = len(y)
    start = min_train
    while start + test_size <= n:
        train = y.iloc[:start]
        test = y.iloc[start:start + test_size]
        splits.append((train, test))
        start += test_size
    return splits


def compute_forecast_errors(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict:
    """Compute standard forecast error metrics."""
    df = pd.DataFrame({"actual": actual, "predicted": predicted}).dropna()
    if len(df) < 2:
        return {"rmsfe": np.nan, "mafe": np.nan, "mape": np.nan, "directional_accuracy": np.nan}
    errors = df["actual"] - df["predicted"]
    abs_errors = errors.abs()
    pct_errors = (abs_errors / df["actual"].abs()).replace([np.inf, -np.inf], np.nan).dropna()
    correct_direction = ((df["actual"].diff() > 0) == (df["predicted"].diff() > 0)).mean()
    return {
        "rmsfe": float(np.sqrt((errors ** 2).mean())),
        "mafe": float(abs_errors.mean()),
        "mape": float(pct_errors.mean()) if len(pct_errors) > 0 else np.nan,
        "directional_accuracy": float(correct_direction),
        "n_obs": len(df),
    }


def diebold_mariano_test(
    errors_a: pd.Series,
    errors_b: pd.Series,
    horizon: int = 1,
) -> dict:
    """Diebold-Mariano test for equal predictive accuracy.

    H0: Both models have equal forecast accuracy.
    """
    df = pd.DataFrame({"e_a": errors_a, "e_b": errors_b}).dropna()
    if len(df) < 10:
        return {"dm_stat": np.nan, "pvalue": np.nan}
    d = df["e_a"] ** 2 - df["e_b"] ** 2
    mean_d = d.mean()
    # Newey-West standard error
    var_d = d.var()
    for h in range(1, horizon):
        autocov = d.iloc[h:].cov(d.iloc[:-h])
        var_d += 2 * (1 - h / horizon) * autocov
    se = np.sqrt(var_d / len(d))
    if se == 0:
        return {"dm_stat": np.nan, "pvalue": np.nan}
    dm_stat = mean_d / se
    pvalue = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return {"dm_stat": float(dm_stat), "pvalue": float(pvalue)}


def evaluate_model(
    model_fn,
    y: pd.Series,
    X: pd.DataFrame | None = None,
    min_train: int = 8,
    test_size: int = 2,
) -> dict:
    """Evaluate a model using expanding window cross-validation."""
    splits = expanding_window_splits(y, min_train=min_train, test_size=test_size)
    predictions = []
    actuals = []
    for train_y, test_y in splits:
        try:
            if X is not None:
                train_X = X.loc[train_y.index]
                model = model_fn(train_y, train_X)
                for idx in test_y.index:
                    pred = model.get("predict_fn", lambda x: np.nan)(X.loc[idx:idx])
                    predictions.append(pred)
                    actuals.append(test_y.loc[idx])
            else:
                model = model_fn(train_y)
                for idx in test_y.index:
                    pred = model.get("predict_fn", lambda x: np.nan)(None)
                    predictions.append(pred)
                    actuals.append(test_y.loc[idx])
        except Exception:
            continue
    if len(predictions) < 2:
        return {"rmsfe": np.nan, "mafe": np.nan, "n_predictions": 0}
    return compute_forecast_errors(pd.Series(actuals), pd.Series(predictions))
