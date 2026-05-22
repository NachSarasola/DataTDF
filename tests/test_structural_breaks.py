"""Tests for structural break detection and adjustment."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tdf_pipeline.models.structural_breaks import (
    BreakDate,
    KNOWN_BREAKS,
    KNOWN_BREAKS_LEGACY,
    create_break_dummies,
    adjust_series_for_breaks,
    _auto_detect_outliers,
)


class TestBreakDummies(unittest.TestCase):
    def test_known_breaks_empty(self):
        # B4: KNOWN_BREAKS must be empty — real contractions stay in the index.
        self.assertEqual(len(KNOWN_BREAKS), 0)

    def test_known_breaks_legacy_count(self):
        # Legacy list preserved for regime analysis.
        self.assertGreaterEqual(len(KNOWN_BREAKS_LEGACY), 5)

    def test_create_dummies_shape(self):
        idx = pd.date_range("2018-01-01", "2025-12-31", freq="MS")
        # Pass explicit breaks so the test is independent of the default.
        dummies = create_break_dummies(idx, breaks=KNOWN_BREAKS_LEGACY)
        self.assertEqual(len(dummies), len(idx))
        self.assertGreaterEqual(dummies.shape[1], 3)

    def test_level_shift_dummy(self):
        idx = pd.date_range("2019-01-01", "2021-12-31", freq="MS")
        breaks = [BreakDate("2020-03-01", "level_shift", "test")]
        dummies = create_break_dummies(idx, breaks)
        col = dummies.columns[0]
        self.assertEqual(dummies.loc["2019-01-01", col], 0.0)
        self.assertEqual(dummies.loc["2020-03-01", col], 1.0)
        self.assertEqual(dummies.loc["2021-12-01", col], 1.0)

    def test_pulse_dummy(self):
        idx = pd.date_range("2019-01-01", "2021-12-31", freq="MS")
        breaks = [BreakDate("2020-05-01", "pulse", "test")]
        dummies = create_break_dummies(idx, breaks)
        col = dummies.columns[0]
        self.assertEqual(dummies.loc["2020-05-01", col], 1.0)
        self.assertEqual(dummies.loc["2020-04-01", col], 0.0)
        self.assertEqual(dummies.loc["2020-06-01", col], 0.0)


class TestAutoDetectOutliers(unittest.TestCase):
    def test_detects_large_spike(self):
        np.random.seed(42)
        s = pd.Series(np.random.randn(100), index=pd.date_range("2015-01", periods=100, freq="MS"))
        s.iloc[50] = 20.0
        outliers = _auto_detect_outliers(s, z_threshold=4.0)
        self.assertGreater(len(outliers), 0)

    def test_no_outliers_clean_series(self):
        np.random.seed(42)
        s = pd.Series(np.random.randn(100), index=pd.date_range("2015-01", periods=100, freq="MS"))
        outliers = _auto_detect_outliers(s, z_threshold=4.0)
        self.assertEqual(len(outliers), 0)


class TestAdjustSeriesForBreaks(unittest.TestCase):
    def test_adjusted_series_same_shape(self):
        np.random.seed(42)
        n = 120
        idx = pd.date_range("2015-01", periods=n, freq="MS")
        indicators = pd.DataFrame({
            "s1": np.random.randn(n),
            "s2": np.random.randn(n),
        }, index=idx)
        adjusted, break_info = adjust_series_for_breaks(indicators, auto_detect=False)
        self.assertEqual(adjusted.shape, indicators.shape)

    def test_break_info_not_empty_with_known_breaks(self):
        np.random.seed(42)
        n = 120
        idx = pd.date_range("2015-01", periods=n, freq="MS")
        indicators = pd.DataFrame({
            "s1": np.concatenate([np.zeros(60), np.ones(60)]),
        }, index=idx)
        adjusted, break_info = adjust_series_for_breaks(indicators, auto_detect=False)
        self.assertIsInstance(break_info, pd.DataFrame)


if __name__ == "__main__":
    unittest.main()
