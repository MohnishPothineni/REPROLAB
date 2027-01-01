"""Safe SymPy-backed Jupyter Notebook (.ipynb) and Python script (.py) exporter."""

from __future__ import annotations

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from reprolab.math_compiler.compiler import CompiledODESystem, compile_ode_system
from reprolab.schemas.model_ir import NotebookExportRequest


def _merged_params_and_ics(
    compiled: CompiledODESystem,
    request: NotebookExportRequest,
) -> tuple[dict[str, float], dict[str, float]]:
    params = dict(compiled.default_params)
    for k, v in request.parameter_overrides.items():
        if k in params:
            params[k] = float(v)
    ics = dict(compiled.default_ics)
    for k, v in request.initial_overrides.items():
        if k in ics:
            ics[k] = float(v)
    return params, ics


def _build_header_markdown(
    compiled: CompiledODESystem,
    params: dict[str, float],
    ics: dict[str, float],
    request: NotebookExportRequest,
) -> str:
    ir = compiled.model_ir
    val = compiled.validation
    lines: list[str] = [
        f"# ReproLab Replication: {ir.paper.title}",
        "",
        f"- **Domain:** {ir.paper.domain}",
    ]
    if ir.paper.source_id:
        lines.append(f"- **Source ID:** `{ir.paper.source_id}`")
    if ir.time_unit:
        lines.append(f"- **Time Variable:** `{ir.time_variable}` ({ir.time_unit})")
    lines.append(f"- **Recommended Solver:** `{val.recommended_solver}`")

    if request.replication_metrics:
        lines.extend(["", "## Replication Metrics"])
        for metric, value in request.replication_metrics.items():
            lines.append(f"- **{metric}:** `{value:.6g}`")

    lines.extend(["", "## Governing ODE System", ""])
    for sv in compiled.state_order:
        latex_rhs = val.canonical_latex.get(sv, "")
        lines.append(f"$$\\frac{{d{sv}}}{{d{ir.time_variable}}} = {latex_rhs}$$")

    lines.extend(["", "## Parameters & Initial Conditions", ""])
    lines.append("| Symbol | Type | Value | Unit |")
    lines.append("|---|---|---:|---|")
    for p in ir.parameters:
        unit = p.unit or "—"
        val_num = params.get(p.symbol, p.value)
        lines.append(f"| `{p.symbol}` | Parameter | {val_num} | {unit} |")
    for sv in ir.state_variables:
        unit = sv.unit or "—"
        ic_num = ics.get(sv.symbol, sv.initial_value)
        lines.append(f"| `{sv.symbol}(0)` | Initial condition | {ic_num} | {unit} |")

    if val.conservation_laws:
        lines.extend(["", "## Detected Conservation Laws"])
        for law in val.conservation_laws:
            lines.append(f"- `{law.expression}` = constant (initial total: `{law.initial_total}`)")

    if val.issues:
        lines.extend(["", "## Validation Notes"])
        for issue in val.issues:
            lines.append(f"- **[{issue.severity.upper()}] {issue.code}:** {issue.message}")

    return "\n".join(lines)


def _format_solve_cell(compiled: CompiledODESystem) -> str:
    solver = compiled.validation.recommended_solver
    jac_arg = ", jac=lambda t, y: ode_jacobian(t, y, PARAMS)" if solver in ("Radau", "BDF") else ""
    lines = [
        f'SOLVER = "{solver}"',
        "t_eval = np.linspace(T_SPAN[0], T_SPAN[1], 300)",
        "y0 = [INITIAL_CONDITIONS[s] for s in STATE_ORDER]",
        f"sol = solve_ivp(lambda t, y: ode_rhs(t, y, PARAMS), T_SPAN, y0, t_eval=t_eval, method=SOLVER, rtol=1e-6, atol=1e-9{jac_arg})",
        "assert sol.success, f'ODE solver failed: {sol.message}'",
        "",
        'print(f"Solved {len(STATE_ORDER)} ODEs using {SOLVER} ({len(sol.t)} points)")',
        "for idx, var in enumerate(STATE_ORDER):",
        "    vals = sol.y[idx]",
        "    peak_t = sol.t[int(np.argmax(vals))]",
        '    print(f"  {var}: min={vals.min():.4g}, max={vals.max():.4g}, final={vals[-1]:.4g}, peak_t={peak_t:.4g}")',
    ]
    if compiled.validation.conservation_laws:
        lines.append("")
        for law in compiled.validation.conservation_laws:
            idxs = [compiled.state_order.index(v) for v in law.variables if v in compiled.state_order]
            if idxs:
                idx_list = repr(idxs)
                lines.append(f"_total = np.sum(sol.y[{idx_list}, :], axis=0)")
                lines.append(f'print("Conservation drift ({law.expression}):", float(np.max(np.abs(_total - _total[0]))))')
    return "\n".join(lines) + "\n"


def _format_plot_cell(compiled: CompiledODESystem) -> str:
    ir = compiled.model_ir
    xlabel = (ir.target_figure.x_label if ir.target_figure and ir.target_figure.x_label else f"{ir.time_variable} ({ir.time_unit})" if ir.time_unit else ir.time_variable)
    ylabel = (ir.target_figure.y_label if ir.target_figure and ir.target_figure.y_label else "State Value")
    title = ir.paper.title.replace('"', '\\"')
    lines = [
        "plt.figure(figsize=(9, 5))",
        "for idx, var in enumerate(STATE_ORDER):",
        "    plt.plot(sol.t, sol.y[idx], linewidth=2.0, label=var)",
        f'plt.xlabel({xlabel!r})',
        f'plt.ylabel({ylabel!r})',
        f'plt.title("{title}")',
        "plt.grid(True, alpha=0.3)",
        "plt.legend()",
        "plt.tight_layout()",
        "plt.show()",
    ]
    return "\n".join(lines) + "\n"


def _format_counterfactual_cell(compiled: CompiledODESystem) -> str:
    primary_param = compiled.param_order[0] if compiled.param_order else None
    primary_state = compiled.state_order[-1] if compiled.state_order else None
    if primary_param is None or primary_state is None:
        return "# No tunable parameters available for counterfactual comparison.\n"
    state_idx = min(1, len(compiled.state_order) - 1) if len(compiled.state_order) >= 2 else 0
    target_var = compiled.state_order[state_idx]
    lines = [
        f"# Counterfactual sensitivity: vary '{primary_param}' by 0.7x, 1.0x, and 1.3x",
        "plt.figure(figsize=(9, 5))",
        "for scale in (0.7, 1.0, 1.3):",
        "    cf_params = dict(PARAMS)",
        f"    cf_params[{primary_param!r}] = PARAMS[{primary_param!r}] * scale",
        "    cf_sol = solve_ivp(lambda t, y: ode_rhs(t, y, cf_params), T_SPAN, y0, t_eval=t_eval, method=SOLVER, rtol=1e-6, atol=1e-9)",
        f'    plt.plot(cf_sol.t, cf_sol.y[{state_idx}], linewidth=2.0, label=f"{target_var} ({primary_param} x {{scale:.1f}})")',
        f'plt.xlabel({compiled.model_ir.time_variable!r})',
        f'plt.ylabel({target_var!r})',
        f'plt.title("Counterfactual Sensitivity: {primary_param}")',
        "plt.grid(True, alpha=0.3)",
        "plt.legend()",
        "plt.tight_layout()",
        "plt.show()",
    ]
    return "\n".join(lines) + "\n"


def export_python_script(request: NotebookExportRequest) -> str:
    """Compile a ModelIR and emit a standalone, runnable Python script."""
    compiled = compile_ode_system(request.model_ir)
    params, ics = _merged_params_and_ics(compiled, request)

    sections = [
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
        _format_solve_cell(compiled).rstrip(),
        "",
        "if __name__ == '__main__':",
        "\n".join(f"    {ln}" for ln in _format_plot_cell(compiled).splitlines()),
    ]
    if request.include_counterfactual_cell and compiled.param_order:
        sections.append("\n".join(f"    {ln}" for ln in _format_counterfactual_cell(compiled).splitlines()))
    return "\n".join(sections) + "\n"


def export_jupyter_notebook(request: NotebookExportRequest) -> dict:
    """Compile a ModelIR and return a schema-validated nbformat v4 Jupyter Notebook dict."""
    compiled = compile_ode_system(request.model_ir)
    params, ics = _merged_params_and_ics(compiled, request)

    cells = [
        new_markdown_cell(_build_header_markdown(compiled, params, ics, request)),
        new_code_cell(
            "import numpy as np\n"
            "from scipy.integrate import solve_ivp\n"
            "import matplotlib.pyplot as plt\n"
        ),
        new_code_cell(
            f"STATE_ORDER = {compiled.state_order!r}\n"
            f"T_SPAN = ({float(compiled.model_ir.time_span[0])!r}, {float(compiled.model_ir.time_span[1])!r})\n"
            f"PARAMS = {params!r}\n"
            f"INITIAL_CONDITIONS = {ics!r}\n"
        ),
        new_code_cell(compiled.to_python_rhs_source(include_jacobian=True)),
        new_code_cell(_format_solve_cell(compiled)),
        new_code_cell(_format_plot_cell(compiled)),
    ]
    if request.include_counterfactual_cell:
        cells.append(new_code_cell(_format_counterfactual_cell(compiled)))

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
    )
    nbformat.validate(nb)
    return dict(nb)
