from __future__ import annotations

from tdf_pipeline.config import Paths
from tdf_pipeline.notebook_builder import build_scientific_notebook


def main() -> None:
    paths = Paths()
    build_scientific_notebook(paths.notebooks / "tdf_scientific_notebook.ipynb")
    print("Notebook generated.")


if __name__ == "__main__":
    main()

