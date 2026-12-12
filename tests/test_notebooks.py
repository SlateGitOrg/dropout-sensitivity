"""Execute each notebook headlessly and compare its summary cell with the package."""

import json
import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from dropout_sensitivity.evaluate import coverage, mean_bias
from dropout_sensitivity.report import analyse

from .conftest import cached_study

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def _execute(path: Path) -> dict:
    os.environ.setdefault("JUPYTER_PLATFORM_DIRS", "1")
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb, kernel_name="python3", timeout=120, resources={"metadata": {"path": str(ROOT)}}
    )
    client.execute()
    cell = next(c for c in nb.cells if "summary" in c.metadata.get("tags", []))
    assert nb.cells[-1] is cell, "the summary cell must be the last cell"
    return json.loads(cell.outputs[0]["text"])


def _path(prefix: str) -> Path:
    return next(p for p in NOTEBOOKS if p.name.startswith(prefix))


def test_there_are_three_notebooks():
    assert len(NOTEBOOKS) == 3


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebooks_are_committed_without_outputs(path):
    nb = nbformat.read(path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert code_cells
    for cell in code_cells:
        assert cell.outputs == []
        assert cell.execution_count is None
    assert sum("summary" in c.metadata.get("tags", []) for c in nb.cells) == 1


def test_notebook_1_summary_matches_the_package():
    summary = _execute(_path("01"))
    assert summary == analyse(4, 50).summary()
    assert summary["tipping_delta"] is not None


def test_notebook_2_summary_matches_the_package():
    summary = _execute(_path("02"))
    study = cached_study(20, 20, "mnar", 100, True)
    expected = {c: round(mean_bias(study, c), 4) for c in ("completers", "locf", "mar_mi", "j2r")}
    assert summary["mean_bias"] == expected
    assert summary["n_rep"] == 20
    assert summary["completers_optimistic_share"] == round(
        float(((study["completers"] - study["full_data"]) < 0).mean()), 4
    )


def test_notebook_3_summary_matches_the_package():
    summary = _execute(_path("03"))
    mar = cached_study(100, 20, "mar", 2000, False)
    mnar = cached_study(20, 20, "mnar", 3000, False)
    assert summary["mar_coverage"] == round(coverage(mar), 4)
    assert summary["bias"] == {
        "mar_trials_mar_mi": round(mean_bias(mar, "mar_mi"), 4),
        "mnar_trials_completers": round(mean_bias(mnar, "completers"), 4),
        "mnar_trials_mar_mi": round(mean_bias(mnar, "mar_mi"), 4),
    }
