"""Validate delivered notebook structure and syntax without rerunning every lesson."""

import ast
import json
from pathlib import Path
import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def test_catalog_complete():
    catalog = json.loads((ROOT / "docs" / "notebook_catalog.json").read_text())
    assert len(catalog) == len(NOTEBOOKS) == 21
    assert {name for name, _ in catalog} == {p.name for p in NOTEBOOKS}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_schema_and_code(path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert not any(output.output_type == "error" for output in cell.outputs)
