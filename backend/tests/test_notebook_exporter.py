"""Tests for Jupyter Notebook v4.5 JSON and standalone Python script export + real subprocess execution."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from reprolab.benchmarks import BENCHMARK_IDS, get_benchmark_model
from reprolab.exporter import export_jupyter_notebook, export_python_script
from reprolab.schemas import NotebookExportRequest


def _run_python(code_path: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "MPLBACKEND": "Agg"}
    return subprocess.run([sys.executable, str(code_path)], capture_output=True, text=True, timeout=30, env=env)


def _assert_valid_v4_notebook(nb: dict) -> None:
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    assert "kernelspec" in nb["metadata"] and "language_info" in nb["metadata"]
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("markdown", "code")
        assert isinstance(cell["id"], str) and cell["id"]
        assert isinstance(cell["metadata"], dict)
        assert isinstance(cell["source"], str)
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None
            assert cell["outputs"] == []


@pytest.mark.parametrize("benchmark_id", BENCHMARK_IDS)
def test_export_notebook_valid_and_executable(benchmark_id: str, tmp_path: Path) -> None:
    ir = get_benchmark_model(benchmark_id)
    nb = export_jupyter_notebook(NotebookExportRequest(model_ir=ir, replication_metrics={"R2": 0.994, "RMSE": 0.12}))
    _assert_valid_v4_notebook(nb)

    code_cells = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    script_path = tmp_path / f"{benchmark_id}_cells.py"
    script_path.write_text("\n\n".join(code_cells), encoding="utf-8")

    result = _run_python(script_path)
    assert result.returncode == 0, f"Notebook cells failed for {benchmark_id}: {result.stderr}"
    assert "Solved " in result.stdout
    for sv in ir.state_variables:
        assert f"{sv.symbol}:" in result.stdout


def test_export_python_script_executes_cleanly(tmp_path: Path) -> None:
    ir = get_benchmark_model("pk_two_compartment")
    script = export_python_script(NotebookExportRequest(model_ir=ir, parameter_overrides={"lambda": 0.3}))
    assert "'lambda': 0.3" in script and "lambda_" in script
    script_path = tmp_path / "pk_model.py"
    script_path.write_text(script, encoding="utf-8")

    result = _run_python(script_path)
    assert result.returncode == 0, f"Exported script failed: {result.stderr}"
    assert "Solved 3 ODEs" in result.stdout and "C_central:" in result.stdout
