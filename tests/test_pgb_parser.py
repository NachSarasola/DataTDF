import unittest
from pathlib import Path

from tdf_pipeline.processing.pgb_closure_parser import parse_modelo_cierre_quarterly_annual


class TestPgbParser(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]
        self.path = self.root / "Modelo cierre 18abr25.xlsx"

    def test_parse_modelo_cierre(self) -> None:
        series, controls = parse_modelo_cierre_quarterly_annual(
            workbook_path=self.path,
            source_priority=200,
            vintage="2026-05-01",
            methodology_ref="test",
        )
        self.assertFalse(series.empty)
        self.assertIn("freq", series.columns)
        self.assertTrue((series["freq"].isin(["Q", "A"])).any())
        self.assertIn("is_pgb_baseline_valid", series.columns)
        self.assertTrue((series["is_pgb_baseline_valid"] == True).any())  # noqa: E712


if __name__ == "__main__":
    unittest.main()

