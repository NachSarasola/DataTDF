"""Tests for outlier detection and level shift correction."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tdf_pipeline.models.outlier_detection import (
    detect_additive_outliers,
    detect_level_shifts,
    correct_additive_outliers,
    process_panel,
    _compute_robust_stats,
)


class TestRobustStats(unittest.TestCase):
    def test_median_and_mad(self):
        s = pd.Series([1, 2, 3, 4, 5, 100])
        median, robust_std = _compute_robust_stats(s)
        self.assertAlmostEqual(median, 3.5, places=1)

    def test_all_same_values(self):
        s = pd.Series([5.0] * 20)
        median, robust_std = _compute_robust_stats(s)
        self.assertEqual(median, 5.0)


class TestAdditiveOutliers(unittest.TestCase):
    def test_detects_large_spike(self):
        np.random.seed(42)
        s = pd.Series(
            np.random.randn(50),
            index=pd.date_range("2020-01", periods=50, freq="MS"),
        )
        s.iloc[25] = 50.0
        outliers = detect_additive_outliers(s, z_threshold=4.0)
        self.assertGreater(len(outliers), 0)
        self.assertEqual(outliers[0].outlier_type, "AO")

    def test_no_outliers_clean_series(self):
        np.random.seed(42)
        s = pd.Series(
            np.random.randn(50),
            index=pd.date_range("2020-01", periods=50, freq="MS"),
        )
        outliers = detect_additive_outliers(s, z_threshold=5.0)
        self.assertEqual(len(outliers), 0)

    def test_short_series_returns_empty(self):
        s = pd.Series([1, 2, 3], index=pd.date_range("2024-01", periods=3, freq="MS"))
        outliers = detect_additive_outliers(s)
        self.assertEqual(len(outliers), 0)


class TestLevelShifts(unittest.TestCase):
    def test_detects_permanent_shift(self):
        s = pd.Series(
            [0.0] * 24 + [20.0] * 24,
            index=pd.date_range("2020-01", periods=48, freq="MS"),
        )
        shifts = detect_level_shifts(s, window=6, z_threshold=2.0)
        self.assertGreater(len(shifts), 0)
        self.assertEqual(shifts[0].outlier_type, "LS")


class TestCorrection(unittest.TestCase):
    def test_corrects_additive_outlier(self):
        idx = pd.date_range("2020-01", periods=10, freq="MS")
        s = pd.Series([1.0, 1.1, 1.0, 1.1, 50.0, 1.0, 1.1, 1.0, 1.1, 1.0], index=idx)
        from tdf_pipeline.models.outlier_detection import OutlierInfo
        outliers = [OutlierInfo(
            date=idx[4], outlier_type="AO", z_score=10.0,
            value=50.0, expected=1.05, corrected=False,
        )]
        corrected, updated = correct_additive_outliers(s, outliers)
        self.assertAlmostEqual(corrected.loc[idx[4]], 1.05, places=1)
        self.assertTrue(updated[0].corrected)


class TestProcessPanel(unittest.TestCase):
    def test_returns_cleaned_and_log(self):
        np.random.seed(42)
        n = 60
        idx = pd.date_range("2019-01", periods=n, freq="MS")
        indicators = pd.DataFrame({
            "s1": np.random.randn(n),
            "s2": np.random.randn(n),
        }, index=idx)
        indicators.loc[idx[30], "s1"] = 100.0

        cleaned, log = process_panel(indicators, ao_z_threshold=4.0)
        self.assertEqual(cleaned.shape, indicators.shape)
        self.assertIsInstance(log, pd.DataFrame)

    def test_short_series_unchanged(self):
        idx = pd.date_range("2024-01", periods=5, freq="MS")
        indicators = pd.DataFrame({"s1": [1, 2, 3, 4, 5]}, index=idx)
        cleaned, _ = process_panel(indicators)
        pd.testing.assert_series_equal(cleaned["s1"], indicators["s1"])


if __name__ == "__main__":
    unittest.main()
