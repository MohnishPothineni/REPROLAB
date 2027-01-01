"""Safe SymPy-to-NumPy/SciPy ODE compiler with preview simulation and Python source generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from sympy.printing.numpy import NumPyPrinter

from reprolab.math_compiler.latex_parser import build_safe_ident_map
from reprolab.math_compiler.validator import validate_model_ir
from reprolab.schemas import ModelIR, PreviewSimulationResponse, ValidationReport


class ModelCompilationError(ValueError):
    """Raised when a ModelIR cannot be compiled into a simulatable ODE system."""

    def __init__(self, message: str, report: ValidationReport) -> None:
        super().__init__(message)
        self.report = report


def _substitute_safe_symbols(expr: sp.Expr, safe_map: dict[str, str]) -> sp.Expr:
    subs = {
        sp.Symbol(orig, real=True): sp.Symbol(safe, real=True)
        for orig, safe in safe_map.items()
        if orig != safe
    }
    return expr.xreplace(subs) if subs else expr


@dataclass
class CompiledODESystem:
    """Compiled, validated ODE system safe for direct SciPy integration."""

    model_ir: ModelIR
    validation: ValidationReport
    state_order: list[str]
    param_order: list[str]
    time_symbol: str
    default_params: dict[str, float]
    default_ics: dict[str, float]
    _rhs_exprs: list[sp.Expr]
    _jac_matrix: sp.Matrix
    _rhs_fn: Callable[..., list[float]]
    _jac_fn: Callable[..., np.ndarray]
    _safe_map: dict[str, str]

    def _ordered_param_values(self, param_overrides: dict[str, float] | None = None) -> list[float]:
        overrides = param_overrides or {}
        return [float(overrides.get(p, self.default_params[p])) for p in self.param_order]

    def rhs(self, t: float, y: np.ndarray, param_overrides: dict[str, float] | None = None) -> np.ndarray:
        p_vals = self._ordered_param_values(param_overrides)
        return np.asarray(self._rhs_fn(float(t), *[float(v) for v in y], *p_vals), dtype=float)

    def jacobian(self, t: float, y: np.ndarray, param_overrides: dict[str, float] | None = None) -> np.ndarray:
        p_vals = self._ordered_param_values(param_overrides)
        n = len(self.state_order)
        return np.asarray(self._jac_fn(float(t), *[float(v) for v in y], *p_vals), dtype=float).reshape((n, n))

    def simulate_preview(
        self,
        parameter_overrides: dict[str, float] | None = None,
        initial_overrides: dict[str, float] | None = None,
        num_points: int = 250,
        method: str = "auto",
    ) -> PreviewSimulationResponse:
        t_start, t_end = self.model_ir.time_span
        t_eval = np.linspace(float(t_start), float(t_end), int(num_points))
        ic_over = initial_overrides or {}
        y0 = np.array([float(ic_over.get(s, self.default_ics[s])) for s in self.state_order], dtype=float)
        solver = self.validation.recommended_solver if method == "auto" else method

        kwargs: dict[str, object] = {"t_eval": t_eval, "method": solver, "rtol": 1e-6, "atol": 1e-9}
        if solver in ("Radau", "BDF"):
            kwargs["jac"] = lambda t, y: self.jacobian(t, y, parameter_overrides)

        sol = solve_ivp(lambda t, y: self.rhs(t, y, parameter_overrides), (float(t_start), float(t_end)), y0, **kwargs)
        if not sol.success:
            return PreviewSimulationResponse(solver_used=solver, success=False, message=sol.message)

        series = {var: [float(v) for v in sol.y[i]] for i, var in enumerate(self.state_order)}
        summary = {
            var: {
                "min": float(np.min(sol.y[i])),
                "max": float(np.max(sol.y[i])),
                "final": float(sol.y[i, -1]),
                "peak_time": float(sol.t[int(np.argmax(sol.y[i]))]),
            }
            for i, var in enumerate(self.state_order)
        }
        conservation_drift: dict[str, float] = {}
        for law in self.validation.conservation_laws:
            indices = [self.state_order.index(v) for v in law.variables if v in self.state_order]
            if indices:
                total_curve = np.sum(sol.y[indices, :], axis=0)
                conservation_drift[law.expression] = float(np.max(np.abs(total_curve - total_curve[0])))

        return PreviewSimulationResponse(
            t=[float(val) for val in sol.t],
            series=series,
            summary=summary,
            solver_used=solver,
            success=True,
            conservation_drift=conservation_drift,
        )

    def _fn_preamble(self) -> list[str]:
        state_unpack = ", ".join(self._safe_map[s] for s in self.state_order)
        lines = [f"    ({state_unpack},) = y" if len(self.state_order) == 1 else f"    {state_unpack} = y"]
        lines.extend(f"    {self._safe_map[p]} = params[{p!r}]" for p in self.param_order)
        t_safe = self._safe_map[self.time_symbol]
        if t_safe != "t":
            lines.append(f"    {t_safe} = t")
        return lines

    def to_python_rhs_source(self, include_jacobian: bool = False) -> str:
        """Render safe Python source code from the validated SymPy AST."""
        printer = NumPyPrinter()
        preamble = self._fn_preamble()
        lines = [
            "def ode_rhs(t, y, params):",
            f'    """Auto-generated safe ODE RHS for: {self.model_ir.paper.title}"""',
            *preamble,
        ]
        ret_vars: list[str] = []
        for var, expr in zip(self.state_order, self._rhs_exprs):
            out_name = f"d_{self._safe_map[var]}_dt"
            lines.append(f"    {out_name} = {printer.doprint(_substitute_safe_symbols(expr, self._safe_map))}")
            ret_vars.append(out_name)
        lines.append(f"    return [{', '.join(ret_vars)}]")

        if include_jacobian:
            rows = [
                "["
                + ", ".join(
                    printer.doprint(_substitute_safe_symbols(self._jac_matrix[i, j], self._safe_map))
                    for j in range(self._jac_matrix.cols)
                )
                + "]"
                for i in range(self._jac_matrix.rows)
            ]
            lines.extend(
                [
                    "",
                    "def ode_jacobian(t, y, params):",
                    '    """Analytical Jacobian matrix df_i/dy_j."""',
                    *preamble,
                    f"    return np.array([{', '.join(rows)}], dtype=float)",
                ]
            )
        return "\n".join(lines) + "\n"


def compile_ode_system(model_ir: ModelIR) -> CompiledODESystem:
    """Validate and compile a ModelIR into a callable, safe SciPy ODE system."""
    report, parsed_eqs, jac_matrix = validate_model_ir(model_ir)
    if not report.is_valid:
        errors = "; ".join(i.message for i in report.issues if i.severity == "error")
        raise ModelCompilationError(f"Model validation failed: {errors}", report)
    if not report.is_simulatable:
        missing = []
        if report.missing_parameters:
            missing.append(f"parameters={report.missing_parameters}")
        if report.missing_initial_conditions:
            missing.append(f"initial_conditions={report.missing_initial_conditions}")
        raise ModelCompilationError(
            f"Model is valid structurally but missing numeric values: {', '.join(missing)}",
            report,
        )

    state_order = [sv.symbol for sv in model_ir.state_variables]
    param_order = [p.symbol for p in model_ir.parameters]
    time_symbol = model_ir.time_variable
    default_ics = {sv.symbol: float(sv.initial_value) for sv in model_ir.state_variables if sv.initial_value is not None}
    default_params = {p.symbol: float(p.value) for p in model_ir.parameters if p.value is not None}

    safe_map = build_safe_ident_map([time_symbol, *state_order, *param_order])
    args = [sp.Symbol(safe_map[s], real=True) for s in (time_symbol, *state_order, *param_order)]

    rhs_exprs = [parsed_eqs[s] for s in state_order]
    rhs_exprs_safe = [_substitute_safe_symbols(e, safe_map) for e in rhs_exprs]
    if jac_matrix is None:
        jac_matrix = sp.Matrix(rhs_exprs).jacobian([sp.Symbol(s, real=True) for s in state_order])
    jac_matrix_safe = jac_matrix.applyfunc(lambda e: _substitute_safe_symbols(e, safe_map))

    return CompiledODESystem(
        model_ir=model_ir,
        validation=report,
        state_order=state_order,
        param_order=param_order,
        time_symbol=time_symbol,
        default_params=default_params,
        default_ics=default_ics,
        _rhs_exprs=rhs_exprs,
        _jac_matrix=jac_matrix,
        _rhs_fn=sp.lambdify(args, rhs_exprs_safe, modules="numpy"),
        _jac_fn=sp.lambdify(args, jac_matrix_safe, modules="numpy"),
        _safe_map=safe_map,
    )
