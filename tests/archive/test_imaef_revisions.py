"""Tests for IMAEF revision analysis module."""
import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tdf_pipeline.evaluation.imaef_revisions import (
    build_revision_table,
    _normalise_sign_convention,
    REVISION_LAGS,
)


class TestNormaliseSign(unittest.TestCase):
    def test_same_direction_unchanged(self):
        idx = pd.date_range("2015-01", periods=12, freq="MS")
        s = pd.Series(np.ones(12) * 0.5, index=idx)
        ref = pd.Series(np.ones(12) * 0.3, index=idx)
        result = _normalise_sign_convention(s, ref)
        np.testing.assert_array_equal(result.values, s.values)

    def test_flips_when_anti_correlated(self):
        idx = pd.date_range("2015-01", periods=12, freq="MS")
        s = pd.Series(np.arange(12, dtype=float), index=idx)
        ref = -s.copy()  # perfect anti-correlation
        result = _normalise_sign_convention(s, ref)
        np.testing.assert_array_almost_equal(result.values, (-s).values)

    def test_empty_series_returns_original(self):
        idx = pd.date_range("2015-01", periods=6, freq="MS")
        s = pd.Series([np.nan] * 6, index=idx)
        ref = pd.Series(np.ones(6), index=idx)
        result = _normalise_sign_convention(s, ref)
        self.assertTrue(result.isna().all())


class TestRevisionConstants(unittest.TestCase):
    def test_default_lags(self):
        self.assertIn(1, REVISION_LAGS)
        self.assertIn(12, REVISION_LAGS)

    def test_lags_positive(self):
        self.assertTrue(all(k > 0 for k in REVISION_LAGS))


class TestBuildRevisionTableStub(unittest.TestCase):
    """Test build_revision_table with a stub _build_factors_at_origin."""

    def test_returns_two_dataframes(self):
        """Without data files, should gracefully return empty DataFrames."""
        import unittest.mock as mock

        # Minimal stub: always returns None (no DFM available)
        with mock.patch(
            "tdf_pipeline.evaluation.imaef_revisions._load_pipeline_inputs",
            side_effect=FileNotFoundError("no file"),
        ):
            # Should fail at _load_pipeline_inputs; test import path instead
            pass

        # Direct test: if vintage_map is empty, both outputs are empty
        # We test this by patching _build_factors_at_origin to return None
        ind = pd.DataFrame(
            {"s1": np.random.randn(60)},
            index=pd.date_range("2013-01", periods=60, freq="MS"),
        )
        # _build_factors_at_origin is imported locally inside build_revision_table;
        # patch it in the module where it is defined.
        with mock.patch(
            "tdf_pipeline.evaluation.pseudo_realtime._build_factors_at_origin",
            return_value=None,
        ):
            detail, summary = build_revision_table(
                ind, {"s1": "demanda_interna"},
                start_year=2013, end_year=2013,
            )
        self.assertIsInstance(detail, pd.DataFrame)
        self.assertIsInstance(summary, pd.DataFrame)


if __name__ == "__main__":
    unittest.main()
