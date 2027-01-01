"""Tests for validated Jupyter Notebook and standalone Python script export + real subprocess execution."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

from reprolab.benchmarks import BENCHMARK_IDS, get_benchmark_model
from reprolab.exporter import export_jupyter_notebook, export_python_script
from reprolab.schemas import NotebookExportRequest


def _run_python_code(code_path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, str(code_path)],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )


@pytest.mark.parametrize("benchmark_id", BENCHMARK_IDS)
def test_export_notebook_valid_and_executable(benchmark_id: str, tmp_path: Path) -> None:
    ir = get_benchmark_model(benchmark_id)
    req = NotebookExportRequest(
        model_ir=ir,
        replication_metrics={"R2": 0.994, "RMSE": 0.12},
        include_counterfactual_cell=True,
    )
    nb_dict = export_jupyter_notebook(req)
    nb_node = nbformat.from_dict(nb_dict)
    nbformat.validate(nb_node)

    # Save .ipynb and also extract all code cells into a runnable script
    ipynb_path = tmp_path / f"{benchmark_id}.ipynb"
    ipynb_path.write_text(json.dumps(nb_dict, indent=2), encoding="utf-8")

    code_cells = [cell["source"] for cell in nb_dict["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 5
    combined_path = tmp_path / f"{benchmark_id}_cells.py"
    combined_path.write_text("\n\n".join(code_cells), encoding="utf-8")

    result = _run_python_code(combined_path)
    assert result.returncode == 0, f"Notebook cells failed for {benchmark_id}: {result.stderr}"
    assert "Solved " in result.stdout
    for sv in ir.state_variables:
        assert f"{sv.symbol}:" in result.stdout


def test_export_python_script_executes_cleanly(tmp_path: Path) -> None:
    ir = get_benchmark_model("pk_two_compartment")
    req = NotebookExportRequest(
        model_ir=ir,
        parameter_overrides={"lambda": 0.3},
        include_counterfactual_cell=True,
    )
    script = export_python_script(req)
    assert "'lambda': 0.3" in script
    assert "lambda_" in script
    script_path = tmp_path / "pk_model.py"
    script_path.write_text(script, encoding="utf-8")

    result = _run_python_code(script_path)
    assert result.returncode == 0, f"Exported script failed: {result.stderr}"
    assert "Solved 3 ODEs" in result.stdout
    assert "C_central:" in result.stdout
