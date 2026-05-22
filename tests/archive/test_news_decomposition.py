"""Tests for news decomposition with Kalman gains."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tdf_pipeline.models.news_decomposition import (
    _extract_kalman_gains,
    _extract_loadings,
    compute_news_kalman,
    compute_news_simple,
)


class MockFilterResults:
    """Minimal mock of DFM filter results for testing."""
    def __init__(self, n_indicators, n_factors):
        self.kalman_gain = np.eye(n_indicators, n_factors)
        self.predicted_state_cov = np.stack([np.eye(n_factors)] * 10, axis=2)
        self.design = np.stack([np.eye(n_factors, n_indicators)[:n_factors, :n_factors]] * 10, axis=2)
        self.obs_cov = np.stack([np.eye(n_indicators) * 0.01] * 10, axis=2)


class MockModel:
    def __init__(self, endog, endog_names):
        self.endog = endog
        self.endog_names = endog_names


class MockResult:
    """Minimal mock of DFM result for testing."""
    def __init__(self, n_indicators=5, n_factors=2, n_months=24):
        np.random.seed(42)
        endog = np.random.randn(n_months, n_indicators)
        endog_names = [f"indicator_{i}" for i in range(n_indicators)]
        self.model = MockModel(endog, endog_names)
        self.filter_results = MockFilterResults(n_indicators, n_factors)

        smoothed_idx = pd.date_range("2020-01", periods=n_months, freq="MS")
        smoothed_data = np.random.randn(n_months, n_factors)
        smoothed_cols = [f"factor_{i}" for i in range(n_factors)]
        self.states = type("States", (), {"smoothed": pd.DataFrame(smoothed_data, index=smoothed_idx, columns=smoothed_cols)})()

        param_names = []
        params = {}
        for i in range(n_indicators):
            for j in range(n_factors):
                pname = f"loading.factor_{j}->{endog_names[i]}"
                param_names.append(pname)
                params[pname] = np.random.randn() * 0.5
        self.param_names = param_names
        self.params = params

    def get_prediction(self):
        idx = pd.date_range("2020-01", periods=24, freq="ME")
        predicted_mean = pd.DataFrame({
            "pgb_growth": np.random.randn(24) * 0.02,
        }, index=idx)
        conf_int = pd.DataFrame({
            "lower pgb_growth": predicted_mean["pgb_growth"] - 0.05,
            "upper pgb_growth": predicted_mean["pgb_growth"] + 0.05,
        }, index=idx)
        return type("Prediction", (), {"predicted_mean": predicted_mean, "conf_int": lambda self, alpha=0.10: conf_int})()


class TestKalmanGainExtraction(unittest.TestCase):
    def test_extract_from_mock(self):
        result = MockResult()
        kg = _extract_kalman_gains(result)
        self.assertIsNotNone(kg)
        self.assertEqual(kg.shape[0], 5)

    def test_extract_loadings(self):
        result = MockResult()
        loadings = _extract_loadings(result, result.model.endog_names)
        self.assertGreater(len(loadings), 0)
        for ind, f_loadings in loadings.items():
            self.assertGreater(len(f_loadings), 0)


class TestNewsDecomposition(unittest.TestCase):
    def test_kalman_news_returns_dataframe(self):
        result_old = MockResult(n_months=23)
        result_new = MockResult(n_months=24)
        tq = pd.Period("2021Q4", "Q")

        df = compute_news_kalman(result_old, result_new, tq)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("contribution", df.columns)
        self.assertIn("kalman_weight", df.columns)

    def test_simple_news_returns_dataframe(self):
        result_old = MockResult(n_months=23)
        result_new = MockResult(n_months=24)
        tq = pd.Period("2021Q4", "Q")

        df = compute_news_simple(result_old, result_new, tq)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("contribution", df.columns)

    def test_contributions_sum_approx_delta(self):
        result_old = MockResult(n_months=23)
        result_new = MockResult(n_months=24)
        tq = pd.Period("2021Q4", "Q")

        df = compute_news_kalman(result_old, result_new, tq)
        if not df.empty and not np.isnan(df["delta_nowcast"].iloc[0]):
            total_contrib = df["contribution"].sum()
            delta = df["delta_nowcast"].iloc[0]
            if abs(delta) > 1e-6:
                self.assertAlmostEqual(total_contrib / delta, 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
