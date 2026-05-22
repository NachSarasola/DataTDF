"""Tests for dynamic indicator screening."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tdf_pipeline.models.indicator_screening import (
    screen_indicators,
    _compute_factor_r2,
)


class TestIndicatorScreening(unittest.TestCase):
    def _make_panel(self):
        np.random.seed(42)
        n = 60
        idx = pd.date_range("2019-01", periods=n, freq="MS")
        common_factor = np.cumsum(np.random.randn(n) * 0.1)
        return pd.DataFrame({
            "good_1": common_factor + np.random.randn(n) * 0.1,
            "good_2": common_factor * 0.9 + np.random.randn(n) * 0.15,
            "good_3": common_factor * 0.7 + np.random.randn(n) * 0.2,
            "good_4": common_factor * 0.6 + np.random.randn(n) * 0.25,
            "good_5": common_factor * 0.5 + np.random.randn(n) * 0.3,
            "good_6": -common_factor * 0.4 + np.random.randn(n) * 0.3,
            "noise_1": np.random.randn(n) * 2.0,
            "noise_2": np.random.randn(n) * 2.0,
        }, index=idx)

    def _make_meta(self):
        return pd.DataFrame({
            "label": ["good_1", "good_2", "good_3", "good_4", "good_5", "good_6", "noise_1", "noise_2"],
            "block": [
                "demanda_interna", "demanda_interna", "demanda_interna",
                "turismo", "turismo", "turismo",
                "industria_hidrocarburos", "industria_hidrocarburos",
            ],
        })

    def test_screening_returns_two_dataframes(self):
        indicators = self._make_panel()
        meta = self._make_meta()
        screened, report = screen_indicators(indicators, meta)
        self.assertIsInstance(screened, pd.DataFrame)
        self.assertIsInstance(report, pd.DataFrame)

    def test_noisy_indicators_excluded(self):
        indicators = self._make_panel()
        meta = self._make_meta()
        screened, report = screen_indicators(indicators, meta, min_r2=0.10, min_corr=0.20)
        excluded = report[report["excluded"]]["indicator"].tolist()
        noise_excluded = [n for n in excluded if n.startswith("noise_")]
        self.assertGreaterEqual(len(noise_excluded), 1, "At least one noise series should be excluded")

    def test_good_indicators_kept(self):
        indicators = self._make_panel()
        meta = self._make_meta()
        screened, report = screen_indicators(indicators, meta, min_r2=0.10, min_corr=0.20)
        kept = screened.columns.tolist()
        self.assertIn("good_1", kept)
        self.assertIn("good_2", kept)

    def test_screened_panel_smaller_or_equal(self):
        indicators = self._make_panel()
        meta = self._make_meta()
        screened, _ = screen_indicators(indicators, meta)
        self.assertLessEqual(screened.shape[1], indicators.shape[1])

    def test_report_has_required_columns(self):
        indicators = self._make_panel()
        meta = self._make_meta()
        _, report = screen_indicators(indicators, meta)
        for col in ["indicator", "block", "r2", "abs_corr", "coverage", "excluded"]:
            self.assertIn(col, report.columns)


if __name__ == "__main__":
    unittest.main()
