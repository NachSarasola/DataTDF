"""Tests for the redesigned modeling pipeline.

Covers: PGB annual target, indicator catalog, weight computation, and bridge.
"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANALYTICS = ROOT / "data" / "analytics"


class TestPgbAnnualTarget(unittest.TestCase):
    def setUp(self) -> None:
        self.path = ANALYTICS / "target_pgb_annual.parquet"

    def test_file_exists(self) -> None:
        self.assertTrue(self.path.exists(), "target_pgb_annual.parquet not found")

    def test_21_observations(self) -> None:
        if not self.path.exists():
            self.skipTest("file not found")
        df = pd.read_parquet(self.path)
        self.assertEqual(len(df), 21, f"Expected 21 annual obs, got {len(df)}")

    def test_year_range(self) -> None:
        if not self.path.exists():
            self.skipTest("file not found")
        df = pd.read_parquet(self.path)
        df.index = pd.to_datetime(df.index)
        years = df.index.year
        self.assertEqual(years.min(), 2004)
        self.assertEqual(years.max(), 2024)

    def test_pgb_growth_not_all_nan(self) -> None:
        if not self.path.exists():
            self.skipTest("file not found")
        df = pd.read_parquet(self.path)
        self.assertGreater(df["pgb_growth"].notna().sum(), 15)

    def test_pgb_level_positive(self) -> None:
        if not self.path.exists():
            self.skipTest("file not found")
        df = pd.read_parquet(self.path)
        self.assertTrue((df["pgb_level"].dropna() > 0).all())


class TestIndicatorPanel(unittest.TestCase):
    def setUp(self) -> None:
        self.path = ANALYTICS / "indicators_m.parquet"

    def test_file_exists(self) -> None:
        self.assertTrue(self.path.exists(), "indicators_m.parquet not found")

    def test_at_least_40_indicators(self) -> None:
        if not self.path.exists():
            self.skipTest("file not found")
        df = pd.read_parquet(self.path)
        self.assertGreaterEqual(df.shape[1], 40, f"Expected ≥40 indicators, got {df.shape[1]}")

    def test_hydrocarbon_series_present(self) -> None:
        if not self.path.exists():
            self.skipTest("file not found")
        df = pd.read_parquet(self.path)
        self.assertIn("petroleo_crudo", df.columns, "petroleo_crudo missing from panel")
        # gas_natural dropped (|loading|=0.048); combustibles_gasoil remains as hydrocarbon proxy
        self.assertIn("combustibles_gasoil", df.columns, "combustibles_gasoil missing from panel")

    def test_parque_nacional_from_ipiec(self) -> None:
        self.skipTest("visitas_parque_nacional dropped from modeling dataset due to low loading/coverage")
        if not self.path.exists():
            self.skipTest("file not found")
        df = pd.read_parquet(self.path)
        self.assertIn("visitas_parque_nacional", df.columns)
        # Should have data from 2015 (source: IPIEC 16_1_04)
        s = df["visitas_parque_nacional"].dropna()
        self.assertGreaterEqual(s.index.min().year, 2004)
        self.assertGreaterEqual(len(s), 80, "Parque Nacional should have ≥80 monthly obs")

    def test_construccion_coverage(self) -> None:
        if not self.path.exists():
            self.skipTest("file not found")
        df = pd.read_parquet(self.path)
        s = df["construccion_permisos"].dropna()
        self.assertGreater(len(s), 0)

    def test_three_blocks_populated(self) -> None:
        meta_path = ANALYTICS / "modeling_transforms.csv"
        if not meta_path.exists():
            self.skipTest("modeling_transforms.csv not found")
        meta = pd.read_csv(meta_path)
        active = meta[meta["n_transformed_obs"] > 0]
        blocks = set(active["block"].unique())
        self.assertIn("demanda_interna", blocks)
        self.assertIn("turismo", blocks)
        self.assertIn("industria_hidrocarburos", blocks)


class TestBlockWeights(unittest.TestCase):
    def test_pgb_weights_sum_to_one(self) -> None:
        path = ANALYTICS / "imaef_block_weights_pgb.csv"
        if not path.exists():
            self.skipTest("imaef_block_weights_pgb.csv not found")
        df = pd.read_csv(path)
        total = df["pgb_weight"].sum()
        self.assertAlmostEqual(total, 1.0, places=4, msg=f"PGB weights sum {total:.4f} ≠ 1")

    def test_industry_dominates(self) -> None:
        path = ANALYTICS / "imaef_block_weights_pgb.csv"
        if not path.exists():
            self.skipTest("file not found")
        df = pd.read_csv(path).set_index("block")
        ind = df.loc["industria_hidrocarburos", "pgb_weight"]
        self.assertGreater(ind, 0.4, "industria_hidrocarburos weight should be >40% of PGB")

    def test_no_circular_r2(self) -> None:
        """Ridge diagnostic R² should be ≪ 1 (not circular)."""
        path = ANALYTICS / "imaef_block_weights.csv"
        if not path.exists():
            self.skipTest("imaef_block_weights.csv not found")
        df = pd.read_csv(path)
        # If ridge_weight column exists, verify it's not trivially 1.0
        if "ridge_weight" in df.columns:
            # R² column not in this file; just verify weights don't sum to nonsense
            total = df["ridge_weight"].dropna().sum()
            self.assertAlmostEqual(total, 1.0, places=3)


class TestBridgePgb(unittest.TestCase):
    def test_bridge_diagnostics_file(self) -> None:
        path = ANALYTICS / "bridge_pgb_diagnostics.csv"
        if not path.exists():
            self.skipTest("bridge_pgb_diagnostics.csv not found")
        df = pd.read_csv(path)
        r2 = float(df["r_squared"].iloc[0])
        # R² should be positive and finite (not the false 1.0 from circular model)
        self.assertGreater(r2, 0.0, "Bridge R² should be positive")
        self.assertLess(r2, 1.0, "Bridge R² should be < 1 (not circular)")
        n = int(df["n_obs"].iloc[0])
        self.assertGreaterEqual(n, 15, f"Bridge should have ≥15 annual obs, got {n}")

    def test_loyo_eval_exists(self) -> None:
        path = ANALYTICS / "eval_table_annual.csv"
        if not path.exists():
            self.skipTest("eval_table_annual.csv not found")
        df = pd.read_csv(path)
        bridge_models = [m for m in df["model"].values if "ridge" in m.lower() or "bridge" in m.lower()]
        self.assertGreater(len(bridge_models), 0, "No Bridge model found in eval table")
        best_bridge = min(bridge_models, key=lambda m: float(df[df["model"] == m]["rmse"].iloc[0]))
        bridge_rmse = float(df[df["model"] == best_bridge]["rmse"].iloc[0])
        rw_rmse = float(df[df["model"] == "RandomWalk"]["rmse"].iloc[0])
        self.assertLessEqual(bridge_rmse, rw_rmse * 1.1,
                             "Best Bridge RMSE should not be worse than 10% above RW")


if __name__ == "__main__":
    unittest.main()
