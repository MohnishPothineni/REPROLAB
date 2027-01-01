"""Safe SymPy-backed Jupyter Notebook (.ipynb) and Python script (.py) exporter."""

from __future__ import annotations

import uuid
from typing import Any

from reprolab.math_compiler.compiler import CompiledODESystem, compile_ode_system
from reprolab.schemas import NotebookExportRequest


def _merged_params_and_ics(
    compiled: CompiledODESystem,
    request: NotebookExportRequest,
) -> tuple[dict[str, float], dict[str, float]]:
    params = {**compiled.default_params, **{k: float(v) for k, v in request.parameter_overrides.items() if k in compiled.default_params}}
    ics = {**compiled.default_ics, **{k: float(v) for k, v in request.initial_overrides.items() if k in compiled.default_ics}}
    return params, ics


def _build_header_markdown(
    compiled: CompiledODESystem,
    params: dict[str, float],
    ics: dict[str, float],
    request: NotebookExportRequest,
) -> str:
    ir, val = compiled.model_ir, compiled.validation
    lines = [
        f"# ReproLab Replication: {ir.paper.title}",
        "",
        f"- **Domain:** {ir.paper.domain}",
        *([f"- **Source ID:** `{ir.paper.source_id}`"] if ir.paper.source_id else []),
        *([f"- **Time Variable:** `{ir.time_variable}` ({ir.time_unit})"] if ir.time_unit else []),
        f"- **Recommended Solver:** `{val.recommended_solver}`",
    ]
    if request.replication_metrics:
        lines.extend(["", "## Replication Metrics", *(f"- **{k}:** `{v:.6g}`" for k, v in request.replication_metrics.items())])

    lines.extend(["", "## Governing ODE System", "", *(f"$$\\frac{{d{sv}}}{{d{ir.time_variable}}} = {val.canonical_latex.get(sv, '')}$$" for sv in compiled.state_order)])
    lines.extend(["", "## Parameters & Initial Conditions", "", "| Symbol | Type | Value | Unit |", "|---|---|---:|---|"])
    lines.extend(f"| `{p.symbol}` | Parameter | {params.get(p.symbol, p.value)} | {p.unit or '—'} |" for p in ir.parameters)
    lines.extend(f"| `{sv.symbol}(0)` | Initial condition | {ics.get(sv.symbol, sv.initial_value)} | {sv.unit or '—'} |" for sv in ir.state_variables)

    if val.conservation_laws:
        lines.extend(["", "## Detected Conservation Laws", *(f"- `{law.expression}` = constant (initial total: `{law.initial_total}`)" for law in val.conservation_laws)])
    if val.issues:
        lines.extend(["", "## Validation Notes", *(f"- **[{i.severity.upper()}] {i.code}:** {i.message}" for i in val.issues)])
    return "\n".join(lines)


def _format_solve_code(compiled: CompiledODESystem) -> str:
    solver = compiled.validation.recommended_solver
    jac_arg = ", jac=lambda t, y: ode_jacobian(t, y, PARAMS)" if solver in ("Radau", "BDF") else ""
    lines = [
        f'SOLVER = "{solver}"',
        "t_eval = np.linspace(T_SPAN[0], T_SPAN[1], 300)",
        "y0 = [INITIAL_CONDITIONS[s] for s in STATE_ORDER]",
        f"sol = solve_ivp(lambda t, y: ode_rhs(t, y, PARAMS), T_SPAN, y0, t_eval=t_eval, method=SOLVER, rtol=1e-6, atol=1e-9{jac_arg})",
        "assert sol.success, f'ODE solver failed: {sol.message}'",
        'print(f"Solved {len(STATE_ORDER)} ODEs using {SOLVER} ({len(sol.t)} points)")',
        "for idx, var in enumerate(STATE_ORDER):",
        "    vals = sol.y[idx]",
        '    print(f"  {var}: min={vals.min():.4g}, max={vals.max():.4g}, final={vals[-1]:.4g}, peak_t={sol.t[int(np.argmax(vals))]:.4g}")',
    ]
    for law in compiled.validation.conservation_laws:
        idxs = [compiled.state_order.index(v) for v in law.variables if v in compiled.state_order]
        if idxs:
            lines.append(f"_total = np.sum(sol.y[{idxs!r}, :], axis=0)")
            lines.append(f'print("Conservation drift ({law.expression}):", float(np.max(np.abs(_total - _total[0]))))')
    return "\n".join(lines) + "\n"


def _format_plot_code(compiled: CompiledODESystem) -> str:
    ir = compiled.model_ir
    tf = ir.target_figure
    xlabel = tf.x_label if tf and tf.x_label else (f"{ir.time_variable} ({ir.time_unit})" if ir.time_unit else ir.time_variable)
    ylabel = tf.y_label if tf and tf.y_label else "State Value"
    return (
        "plt.figure(figsize=(9, 5))\n"
        "for idx, var in enumerate(STATE_ORDER):\n"
        "    plt.plot(sol.t, sol.y[idx], linewidth=2.0, label=var)\n"
        f"plt.xlabel({xlabel!r})\n"
        f"plt.ylabel({ylabel!r})\n"
        f"plt.title({ir.paper.title!r})\n"
        "plt.grid(True, alpha=0.3)\n"
        "plt.legend()\n"
        "plt.tight_layout()\n"
        "plt.show()\n"
    )


def _cell(cell_type: str, source: str) -> dict[str, Any]:
    base: dict[str, Any] = {
        "cell_type": cell_type,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": source,
    }
    if cell_type == "code":
        base["execution_count"] = None
        base["outputs"] = []
    return base


def export_python_script(request: NotebookExportRequest) -> str:
    """Compile a ModelIR and emit a standalone, runnable Python script."""
    compiled = compile_ode_system(request.model_ir)
    params, ics = _merged_params_and_ics(compiled, request)
    plot_indented = "\n".join(f"    {ln}" for ln in _format_plot_code(compiled).splitlines())
    return "\n".join(
        [
            f'"""ReproLab standalone replication script: {compiled.model_ir.paper.title}"""',
            "import numpy as np",
            "from scipy.integrate import solve_ivp",
            "import matplotlib.pyplot as plt",
            "",
            f"STATE_ORDER = {compiled.state_order!r}",
            f"T_SPAN = ({float(compiled.model_ir.time_span[0])!r}, {float(compiled.model_ir.time_span[1])!r})",
            f"PARAMS = {params!r}",
            f"INITIAL_CONDITIONS = {ics!r}",
            "",
            compiled.to_python_rhs_source(include_jacobian=True).rstrip(),
            "",
            _format_solve_code(compiled).rstrip(),
            "",
            "if __name__ == '__main__':",
            plot_indented,
            "",
        ]
    )


def export_jupyter_notebook(request: NotebookExportRequest) -> dict[str, Any]:
    """Compile a ModelIR and return a standard nbformat v4.5 Jupyter Notebook dict."""
    compiled = compile_ode_system(request.model_ir)
    params, ics = _merged_params_and_ics(compiled, request)
    cells = [
        _cell("markdown", _build_header_markdown(compiled, params, ics, request)),
        _cell("code", "import numpy as np\nfrom scipy.integrate import solve_ivp\nimport matplotlib.pyplot as plt\n"),
        _cell(
            "code",
            f"STATE_ORDER = {compiled.state_order!r}\n"
            f"T_SPAN = ({float(compiled.model_ir.time_span[0])!r}, {float(compiled.model_ir.time_span[1])!r})\n"
            f"PARAMS = {params!r}\n"
            f"INITIAL_CONDITIONS = {ics!r}\n",
        ),
        _cell("code", compiled.to_python_rhs_source(include_jacobian=True)),
        _cell("code", _format_solve_code(compiled)),
        _cell("code", _format_plot_code(compiled)),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": cells,
    }
