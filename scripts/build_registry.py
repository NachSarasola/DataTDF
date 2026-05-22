from __future__ import annotations

from datetime import date

from tdf_pipeline.config import Paths
from tdf_pipeline.io.ipiec_registry import IpiecRegistryBuilder


def main() -> None:
    paths = Paths()
    paths.registry.mkdir(parents=True, exist_ok=True)
    snap = date.today().replace(day=1)
    builder = IpiecRegistryBuilder()
    df = builder.build(snapshot_date=snap)
    out = paths.registry / "ipiec_registry_latest.parquet"
    try:
        df.to_parquet(out, index=False)
    except Exception:
        pass
    df.to_csv(paths.registry / "ipiec_registry_latest.csv", index=False)
    print(f"Registry rows: {len(df)}")


if __name__ == "__main__":
    main()

