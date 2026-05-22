import unittest

from tdf_pipeline.io.ipiec_registry import IpiecRegistryBuilder


class TestIpiecRegistry(unittest.TestCase):
    def test_registry_build(self) -> None:
        builder = IpiecRegistryBuilder(timeout_seconds=40)
        df = builder.build()
        self.assertFalse(df.empty)
        self.assertIn("source_dataset", df.columns)
        self.assertIn("url", df.columns)
        self.assertGreaterEqual(df["url"].nunique(), 80)
        self.assertTrue((df["source_dataset"] == "13_1_09").any())


if __name__ == "__main__":
    unittest.main()

