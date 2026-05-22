"""Tests for the Termómetro de Actividad Reciente (TAR) mathematics and cohort classification."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYTICS = ROOT / "data" / "analytics"

class TestTermometroTAR(unittest.TestCase):
    def setUp(self) -> None:
        self.transforms_path = ANALYTICS / "modeling_transforms.csv"
        self.indicators_path = ANALYTICS / "indicators_m.parquet"
        self.loadings_path = ANALYTICS / "dfm_loadings.csv"

    def test_files_exist(self) -> None:
        self.assertTrue(self.transforms_path.exists(), "modeling_transforms.csv not found")
        self.assertTrue(self.indicators_path.exists(), "indicators_m.parquet not found")
        self.assertTrue(self.loadings_path.exists(), "dfm_loadings.csv not found")

    def test_dynamic_cohort_classification(self) -> None:
        """Verify that indicators are correctly classified into cohorts by latency."""
        if not (self.transforms_path.exists() and self.indicators_path.exists()):
            self.skipTest("Missing data files")

        transforms = pd.read_csv(self.transforms_path)
        indicators = pd.read_parquet(self.indicators_path)
        max_overall_date = indicators.index.max()

        freshness_list = []
        for _, row in transforms.iterrows():
            lbl = row["label"]
            if lbl not in indicators.columns:
                continue
            
            s = indicators[lbl].dropna()
            if s.empty:
                continue
                
            date_max = s.index.max()
            delta_months = (max_overall_date.year - date_max.year) * 12 + (max_overall_date.month - date_max.month)
            
            if delta_months > 12:
                cohort = "Grupo C"
            elif delta_months > 3:
                cohort = "Grupo B"
            else:
                cohort = "Grupo A"
                
            freshness_list.append({
                "label": lbl,
                "cohort": cohort,
                "delta": delta_months
            })

        freshness_df = pd.DataFrame(freshness_list)
        grupo_a = freshness_df[freshness_df["cohort"] == "Grupo A"]["label"].tolist()

        # Assert key high-frequency indicators are classified in Grupo A
        expected_grupo_a = [
            "recaudacion_total",
            "construccion_permisos",
            "elec_grandes_demandas",
            "elec_medianas_demandas",
            "petroleo_crudo",
            "combustibles_ventas",
            "combustibles_gasoil"
        ]
        
        for var in expected_grupo_a:
            self.assertIn(var, grupo_a, f"Expected {var} to be in Grupo A (Alta Frecuencia), but it was not.")

    def test_tar_diffusion_math(self) -> None:
        """Test the mathematical bounds and calculations of TAR-D (Diffusion)."""
        # Create mock data with 4 variables
        mock_data = pd.DataFrame({
            "var1": [0.05, -0.02, 0.00, 0.01],
            "var2": [0.12, -0.05, -0.01, 0.03],
            "var3": [0.00, -0.01, 0.00, -0.02],
            "var4": [np.nan, 0.04, -0.03, np.nan] # Test nan handling
        })
        
        active_vars = ["var1", "var2", "var3", "var4"]
        
        tar_d_list = []
        for t, row_t in mock_data.iterrows():
            # active variables (not null)
            active = [v for v in active_vars if pd.notna(row_t[v])]
            pos_count = sum(row_t[v] > 0 for v in active)
            tar_d = 100.0 * pos_count / len(active)
            tar_d_list.append(tar_d)
            
        # Row 0: var1=0.05 (>0), var2=0.12 (>0), var3=0.00 (<=0), var4=NaN (ignored) -> Active: 3, Positive: 2. Diffusion = 66.67%
        self.assertAlmostEqual(tar_d_list[0], 66.6666667, places=5)
        
        # Row 1: var1=-0.02, var2=-0.05, var3=-0.01, var4=0.04 -> Active: 4, Positive: 1. Diffusion = 25.0%
        self.assertEqual(tar_d_list[1], 25.0)
        
        # Row 2: var1=0.00, var2=-0.01, var3=0.00, var4=-0.03 -> Active: 4, Positive: 0. Diffusion = 0.0%
        self.assertEqual(tar_d_list[2], 0.0)
        
        # Row 3: var1=0.01, var2=0.03, var3=-0.02, var4=NaN -> Active: 3, Positive: 2. Diffusion = 66.67%
        self.assertAlmostEqual(tar_d_list[3], 66.6666667, places=5)
        
        # Assert bounds [0, 100]
        for d in tar_d_list:
            self.assertGreaterEqual(d, 0.0)
            self.assertLessEqual(d, 100.0)

    def test_tar_synthetic_composite_math_and_shocks(self) -> None:
        """Test that TAR-S responds to standard deviations and loadings, and behaves correctly under shocks."""
        # Setup mock parameters
        grupo_a = ["var1", "var2", "var3"]
        means = {"var1": 0.0, "var2": 0.0, "var3": 0.0}
        stds = {"var1": 0.1, "var2": 0.2, "var3": 0.05}
        loadings = {"var1": 0.15, "var2": 0.08, "var3": -0.06}
        
        # Base values (no shock)
        val_base = {"var1": 0.0, "var2": 0.0, "var3": 0.0}
        
        def calc_tar_s(vals):
            weighted_sum = 0.0
            sum_abs_loadings = 0.0
            for v in grupo_a:
                z = (vals[v] - means[v]) / stds[v]
                l = loadings[v]
                weighted_sum += l * z
                sum_abs_loadings += abs(l)
            return weighted_sum / sum_abs_loadings
            
        tar_base = calc_tar_s(val_base)
        self.assertEqual(tar_base, 0.0, "Base index at mean values should be exactly 0")
        
        # 1. Apply positive shock to var1 (positive loading)
        val_shock_pos = {"var1": 0.1, "var2": 0.0, "var3": 0.0} # +1 std deviation shock
        tar_shock_pos = calc_tar_s(val_shock_pos)
        
        # Expected calculation:
        # z1 = 0.1/0.1 = 1.0
        # z2 = 0.0, z3 = 0.0
        # weighted_sum = 0.15 * 1.0 = 0.15
        # sum_abs_loadings = 0.15 + 0.08 + 0.06 = 0.29
        # tar_s = 0.15 / 0.29 = 0.51724
        expected_pos = 0.15 / 0.29
        self.assertAlmostEqual(tar_shock_pos, expected_pos, places=5)
        self.assertGreater(tar_shock_pos, 0.0, "Positive shock to positive loading should increase TAR-S")
        
        # 2. Apply positive shock to var3 (negative loading)
        val_shock_neg = {"var1": 0.0, "var2": 0.0, "var3": 0.05} # +1 std deviation shock
        tar_shock_neg = calc_tar_s(val_shock_neg)
        
        # Expected calculation:
        # z1 = 0.0, z2 = 0.0
        # z3 = 0.05/0.05 = 1.0
        # weighted_sum = -0.06 * 1.0 = -0.06
        # sum_abs_loadings = 0.29
        # tar_s = -0.06 / 0.29 = -0.20689
        expected_neg = -0.06 / 0.29
        self.assertAlmostEqual(tar_shock_neg, expected_neg, places=5)
        self.assertLess(tar_shock_neg, 0.0, "Positive shock to negative loading should decrease TAR-S")


if __name__ == "__main__":
    unittest.main()
