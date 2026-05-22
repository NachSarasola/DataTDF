"""Tests for nowcast ensemble."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tdf_pipeline.models.ensemble import (
    ensemble_nowcast,
    _fit_arima,
)


class TestEnsembleNowcast(unittest.TestCase):
    def test_equal_weights(self):
        result = ensemble_nowcast(
            dfm_nowcast=2.0, dfm_se=0.5,
            bridge_nowcast=2.5, bridge_se=0.6,
            arima_nowcast=1.8, arima_se=0.7,
            method="equal",
        )
        expected = (2.0 + 2.5 + 1.8) / 3
        self.assertAlmostEqual(result["ensemble_nowcast"], expected, places=4)
        self.assertEqual(result["n_models"], 3)

    def test_handles_nan_forecast(self):
        result = ensemble_nowcast(
            dfm_nowcast=2.0, dfm_se=0.5,
            bridge_nowcast=np.nan, bridge_se=0.6,
            arima_nowcast=1.8, arima_se=0.7,
            method="equal",
        )
        expected = (2.0 + 1.8) / 2
        self.assertAlmostEqual(result["ensemble_nowcast"], expected, places=4)
        self.assertEqual(result["n_models"], 2)

    def test_all_nan_returns_nan(self):
        result = ensemble_nowcast(
            dfm_nowcast=np.nan, dfm_se=0.5,
            bridge_nowcast=np.nan, bridge_se=0.6,
            arima_nowcast=np.nan, arima_se=0.7,
            method="equal",
        )
        self.assertTrue(np.isnan(result["ensemble_nowcast"]))

    def test_custom_weights(self):
        result = ensemble_nowcast(
            dfm_nowcast=2.0, dfm_se=0.5,
            bridge_nowcast=3.0, bridge_se=0.6,
            arima_nowcast=4.0, arima_se=0.7,
            weights={"dfm": 0.6, "bridge": 0.3, "arima": 0.1},
        )
        expected = 2.0 * 0.6 + 3.0 * 0.3 + 4.0 * 0.1
        self.assertAlmostEqual(result["ensemble_nowcast"], expected, places=4)

    def test_ci_wider_than_nowcast(self):
        result = ensemble_nowcast(
            dfm_nowcast=2.0, dfm_se=1.0,
            bridge_nowcast=2.0, bridge_se=1.0,
            arima_nowcast=2.0, arima_se=1.0,
            method="equal",
        )
        self.assertLess(result["ci_low"], result["ensemble_nowcast"])
        self.assertGreater(result["ci_high"], result["ensemble_nowcast"])


class TestFitARIMA(unittest.TestCase):
    def test_returns_forecast(self):
        np.random.seed(42)
        y = pd.Series(
            np.cumsum(np.random.randn(30)) * 0.1,
            index=pd.date_range("2000", periods=30, freq="YE"),
        )
        result = _fit_arima(y)
        self.assertFalse(np.isnan(result["forecast"]))
        self.assertIn("order", result)

    def test_short_series_returns_nan(self):
        y = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2020", periods=3, freq="YE"))
        result = _fit_arima(y)
        self.assertTrue(np.isnan(result["forecast"]))


if __name__ == "__main__":
    unittest.main()
