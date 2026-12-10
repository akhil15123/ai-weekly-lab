"""Keep the walkthrough notebook runnable: execute every code cell in order."""

import contextlib
import io
import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "acceptance_rule.ipynb"


@pytest.fixture(scope="module")
def run():
    nb = json.loads(NOTEBOOK.read_text())
    ns: dict = {}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), str(NOTEBOOK), "exec"), ns)
    return ns, out.getvalue()


def test_notebook_executes(run):
    _, text = run
    assert "exactly p" in text


def test_notebook_conclusions_hold(run):
    ns, _ = run
    np = ns["np"]
    assert np.allclose(ns["total"], ns["p"])
    assert abs(ns["alpha"] - 0.6) < 1e-12
    assert abs(ns["st"].acceptance_rate - ns["alpha"]) < 0.02
