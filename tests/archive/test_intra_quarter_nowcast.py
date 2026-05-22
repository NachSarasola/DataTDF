"""Tests for intra-quarter nowcast with ragged edge."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tdf_pipeline.models.intra_quarter_nowcast import (
    _get_quarter_months,
    _project_factor_ar1,
    nowcast_intra_quarter,
)


class TestQuarterMonths(unittest.TestCase):
    def test_returns_three_months(self):
        q = pd.Period("2024Q1", "Q")
        months = _get_quarter_months(q)
        self.assertEqual(len(months), 3)
        self.assertEqual(months[0], pd.Period("2024-01", "M"))
        self.assertEqual(months[1], pd.Period("2024-02", "M"))
        self.assertEqual(months[2], pd.Period("2024-03", "M"))


class TestProjectFactorAR1(unittest.TestCase):
    def test_projects_forward(self):
        np.random.seed(42)
        factor = pd.Series(
            np.cumsum(np.random.randn(50)),
            index=pd.date_range("2020-01", periods=50, freq="MS"),
        )
        proj, se = _project_factor_ar1(factor, n_steps=3)
        self.assertEqual(len(proj), 3)
        self.assertEqual(len(se), 3)
        self.assertFalse(np.isnan(proj).all())

    def test_short_series_returns_nan(self):
        factor = pd.Series([1.0, 2.0], index=pd.date_range("2024-01", periods=2, freq="MS"))
        proj, se = _project_factor_ar1(factor, n_steps=2)
        self.assertTrue(np.isnan(proj).all())


class TestIntraQuarterNowcast(unittest.TestCase):
    def _make_indicators(self, n_months=36):
        np.random.seed(42)
        idx = pd.date_range("2021-01", periods=n_months, freq="MS")
        return pd.DataFrame({
            "s1": np.random.randn(n_months),
            "s2": np.random.randn(n_months),
            "s3": np.random.randn(n_months),
        }, index=idx)

    def test_returns_dataframe(self):
        indicators = self._make_indicators()
        target_q = pd.DataFrame()
        result = nowcast_intra_quarter(
            indicators, target_q,
            bridge_reg=None, bridge_residual_std=0.05,
            current_quarter=pd.Period("2023Q1", "Q"),
            label_to_block={"s1": "demanda_interna", "s2": "turismo", "s3": "industria_hidrocarburos"},
        )
        self.assertIsInstance(result, pd.DataFrame)
        if not result.empty:
            self.assertIn("nowcast", result.columns)
            self.assertIn("months_observed", result.columns)
            self.assertIn("months_projected", result.columns)

    def test_vintage_months_in_output(self):
        indicators = self._make_indicators(48)
        target_q = pd.DataFrame()
        result = nowcast_intra_quarter(
            indicators, target_q,
            bridge_reg=None, bridge_residual_std=0.05,
            current_quarter=pd.Period("2023Q4", "Q"),
            label_to_block={"s1": "demanda_interna", "s2": "turismo", "s3": "industria_hidrocarburos"},
        )
        if not result.empty:
            self.assertIn("vintage_month", result.columns)


if __name__ == "__main__":
    unittest.main()
