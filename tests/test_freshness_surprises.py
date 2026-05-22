"""Tests for the Data Freshness & Statistical Surprises monitoring logic.

Covers standard lag calculations and surprise detection algorithms.
"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANALYTICS = ROOT / "data" / "analytics"


class TestFreshnessAndSurprises(unittest.TestCase):
    def setUp(self) -> None:
        self.transforms_path = ANALYTICS / "modeling_transforms.csv"
        self.indicators_path = ANALYTICS / "indicators_m.parquet"

    def test_files_exist(self) -> None:
        self.assertTrue(self.transforms_path.exists(), "modeling_transforms.csv not found")
        self.assertTrue(self.indicators_path.exists(), "indicators_m.parquet not found")

    def test_theoretical_lags(self) -> None:
        if not self.transforms_path.exists():
            self.skipTest("Missing modeling_transforms.csv")
            
        transforms = pd.read_csv(self.transforms_path)
        
        # Test standard lag function logic
        def get_standard_lag_months(row: pd.Series) -> int:
            is_q = bool(row.get("is_quarterly", False))
            src = str(row.get("source", ""))
            if "eph" in src or "curated" in src:
                return 6
            return 4 if is_q else 2

        # Check typical EPH / curated sources
        eph_row = pd.Series({"source": "eph_manual", "is_quarterly": True})
        self.assertEqual(get_standard_lag_months(eph_row), 6)

        # Check typical monthly ipiec source
        ipiec_m_row = pd.Series({"source": "ipiec_targeted", "is_quarterly": False})
        self.assertEqual(get_standard_lag_months(ipiec_m_row), 2)

        # Check typical quarterly ipiec source
        ipiec_q_row = pd.Series({"source": "ipiec_targeted", "is_quarterly": True})
        self.assertEqual(get_standard_lag_months(ipiec_q_row), 4)

    def test_surprise_detection_with_synthetic_outlier(self) -> None:
        """Verify that an injected extreme shock is correctly identified as the top statistical surprise."""
        if not (self.transforms_path.exists() and self.indicators_path.exists()):
            self.skipTest("Missing data files")

        transforms = pd.read_csv(self.transforms_path)
        indicators = pd.read_parquet(self.indicators_path)

        # Build synthetic panel of indicators
        # Inject an extreme positive shock to a specific target variable
        target_var = "supermerc_ventas_total"
        self.assertIn(target_var, indicators.columns)

        synthetic_panel = indicators.copy()
        
        # Get historical data of target variable (excluding last row)
        history = synthetic_panel[target_var].dropna().iloc[:-1]
        mu, sd = history.mean(), history.std()
        
        # Inject extreme outlier in the last observation (e.g., +10 standard deviations)
        extreme_value = mu + 10.0 * sd
        synthetic_panel.loc[synthetic_panel.index[-1], target_var] = extreme_value

        # Run surprise detection algorithm
        surprises = []
        max_overall_date = synthetic_panel.index.max()

        for _, row in transforms.iterrows():
            lbl = row["label"]
            if lbl not in synthetic_panel.columns:
                continue
            
            s = synthetic_panel[lbl].dropna()
            if len(s) < 24:
                continue
                
            hist = s.iloc[:-1]
            m, d = hist.mean(), hist.std()
            if d == 0 or np.isnan(d):
                continue
                
            val = s.iloc[-1]
            date_last = s.index[-1]
            
            # Check recent release window
            lag = (max_overall_date.year - date_last.year) * 12 + (max_overall_date.month - date_last.month)
            if lag > 4:
                continue
                
            z = (val - m) / d
            surprises.append({
                "label": lbl,
                "z_score": z,
                "abs_z": abs(z)
            })

        surprises_df = pd.DataFrame(surprises)
        self.assertFalse(surprises_df.empty)

        # Sort by absolute surprise size
        surprises_df = surprises_df.sort_values("abs_z", ascending=False).reset_index(drop=True)

        # Assert that our injected outlier is indeed at the top
        top_surprise = surprises_df.loc[0, "label"]
        self.assertEqual(top_surprise, target_var, "The injected outlier was not detected as the top surprise")
        
        # Assert its Z-score is very large
        top_z = surprises_df.loc[0, "z_score"]
        self.assertGreater(top_z, 8.0, f"Expected very high Z-score for outlier, got {top_z:.1f}")


if __name__ == "__main__":
    unittest.main()
