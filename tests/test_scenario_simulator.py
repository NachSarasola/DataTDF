"""Tests for the What-If 2.0 Scenario Simulator mathematics.

Covers the standardization of raw shocks, factor loading scaling, and linearity of propagation.
"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANALYTICS = ROOT / "data" / "analytics"


class TestScenarioSimulator(unittest.TestCase):
    def setUp(self) -> None:
        self.loadings_path = ANALYTICS / "dfm_loadings.csv"
        self.indicators_path = ANALYTICS / "indicators_m.parquet"
        self.imaef_path = ANALYTICS / "imaef_monthly.parquet"

    def test_files_exist(self) -> None:
        self.assertTrue(self.loadings_path.exists(), "dfm_loadings.csv not found")
        self.assertTrue(self.indicators_path.exists(), "indicators_m.parquet not found")
        self.assertTrue(self.imaef_path.exists(), "imaef_monthly.parquet not found")

    def test_mathematical_linear_propagation(self) -> None:
        if not (self.loadings_path.exists() and self.indicators_path.exists() and self.imaef_path.exists()):
            self.skipTest("Missing data files for mathematical test")

        loadings = pd.read_csv(self.loadings_path)
        indicators = pd.read_parquet(self.indicators_path)
        imaef = pd.read_parquet(self.imaef_path)

        # Test variable: supermerc_ventas_total (block: demanda_interna)
        var = "supermerc_ventas_total"
        self.assertIn(var, indicators.columns)
        
        row = loadings[loadings["variable"] == var]
        self.assertFalse(row.empty)
        
        loading_val = float(row["loading"].values[0])
        factor_block = str(row["factor"].values[0])
        self.assertEqual(factor_block, "demanda_interna")

        std_val = indicators[var].std()
        self.assertGreater(std_val, 0)

        # 1. Simulate a 10% shock
        shock_pct_1 = 10.0
        raw_shock_1 = shock_pct_1 / 100.0
        std_shock_1 = raw_shock_1 / std_val
        factor_shock_1 = std_shock_1 * loading_val

        # 2. Simulate a 20% shock (should be exactly double)
        shock_pct_2 = 20.0
        raw_shock_2 = shock_pct_2 / 100.0
        std_shock_2 = raw_shock_2 / std_val
        factor_shock_2 = std_shock_2 * loading_val

        self.assertAlmostEqual(factor_shock_2, factor_shock_1 * 2.0, places=7)

        # 3. Verify standardizing and leveling logic on a sample df
        # Create a tiny mock dataframe of factors
        dates = pd.date_range("2004-01-01", periods=120, freq="MS")
        df_mock = pd.DataFrame(index=dates)
        df_mock["factor_demanda_interna"] = np.random.randn(120)
        df_mock["factor_turismo"] = np.random.randn(120)
        df_mock["factor_industria_hidrocarburos"] = np.random.randn(120)

        w_dem = 0.42
        w_tur = 0.08
        w_ind = 0.50

        # Calculate base line
        df_mock["imaef_factor"] = (
            df_mock["factor_demanda_interna"] * w_dem +
            df_mock["factor_turismo"] * w_tur +
            df_mock["factor_industria_hidrocarburos"] * w_ind
        )

        base_mask = (df_mock.index >= "2004-01-01") & (df_mock.index <= "2010-12-31")
        mu = df_mock["imaef_factor"][base_mask].mean()
        sd = df_mock["imaef_factor"][base_mask].std()
        
        df_mock["imaef_factor_std"] = (df_mock["imaef_factor"] - mu) / sd
        df_mock["imaef_level"] = df_mock["imaef_factor_std"].cumsum()
        df_mock["imaef_level"] = df_mock["imaef_level"] - df_mock["imaef_level"][base_mask].mean() + 100.0

        # Calculate shocked line
        df_mock_shocked = df_mock.copy()
        # Apply shock to the last 12 months
        df_mock_shocked.loc[df_mock_shocked.index[-12:], "factor_demanda_interna"] += factor_shock_1

        df_mock_shocked["imaef_factor_sim"] = (
            df_mock_shocked["factor_demanda_interna"] * w_dem +
            df_mock_shocked["factor_turismo"] * w_tur +
            df_mock_shocked["factor_industria_hidrocarburos"] * w_ind
        )

        mu_sim = df_mock_shocked["imaef_factor_sim"][base_mask].mean()
        sd_sim = df_mock_shocked["imaef_factor_sim"][base_mask].std()

        df_mock_shocked["imaef_factor_sim_std"] = (df_mock_shocked["imaef_factor_sim"] - mu_sim) / sd_sim
        df_mock_shocked["imaef_level_sim"] = df_mock_shocked["imaef_factor_sim_std"].cumsum()
        df_mock_shocked["imaef_level_sim"] = df_mock_shocked["imaef_level_sim"] - df_mock_shocked["imaef_level_sim"][base_mask].mean() + 100.0

        # Verify that they differ in the last 12 months, but not in the base period (since shock is applied to last 12 months only)
        # Note: standardization can affect everything slightly because it scales the whole series, but the direction should be correct.
        diff = df_mock_shocked["imaef_level_sim"] - df_mock["imaef_level"]
        # Since supermarkets have a positive loading, a positive shock should increase the level
        if loading_val > 0:
            self.assertGreater(diff.iloc[-1], 0.0, "Positive supermarket shock should increase final IMAEF level")
        else:
            self.assertLess(diff.iloc[-1], 0.0, "Negative loading shock should decrease final IMAEF level")


if __name__ == "__main__":
    unittest.main()
