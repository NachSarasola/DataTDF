import unittest
from pathlib import Path

from tdf_pipeline.io.excel_xml import WorkbookXML, detect_workbook_errors_and_links


class TestExcelParser(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]
        self.bem_path = self.root / "datos_informes_R.xlsx"
        self.pgb_path = self.root / "Modelo cierre 18abr25.xlsx"

    def test_workbook_can_open(self) -> None:
        wb = WorkbookXML(self.bem_path)
        try:
            self.assertGreater(len(wb.sheet_names), 10)
        finally:
            wb.close()

    def test_extract_series_from_bem_sheet(self) -> None:
        wb = WorkbookXML(self.bem_path)
        try:
            series, catalog, errors = wb.extract_series(
                sheet_name="BEM_1",
                source_file=self.bem_path.name,
                source_dataset="BEM_1",
                source_priority=100,
                vintage="2026-05-01",
            )
        finally:
            wb.close()
        self.assertFalse(series.empty)
        self.assertFalse(catalog.empty)
        self.assertIn("value", series.columns)
        self.assertIn("series_id", catalog.columns)

    def test_detect_errors_and_external_links(self) -> None:
        errors, links = detect_workbook_errors_and_links(self.pgb_path)
        self.assertIsNotNone(errors)
        self.assertIsNotNone(links)
        self.assertGreater(len(links), 0)


if __name__ == "__main__":
    unittest.main()

