"""Numerical integration of a compiled model for arbitrary parameter and initial values."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from reprolab.math_compiler.compiler import compile_ode_system
from reprolab.schemas import ModelIR

_PLACEHOLDER = 1.0
_MAX_RHS_EVALUATIONS = 10_000  # Typical models need under 2,000.


class SimulationError(ValueError):
    """Raised when the ODE system cannot be integrated for the given values."""


@dataclass(frozen=True)
class Trajectory:
    t: np.ndarray
    series: dict[str, np.ndarray]


class Simulator:
    """Integrates a model whose parameters and initial conditions share one ``{symbol: value}`` dict.

    The validator guarantees that state variables and parameters never share a symbol, so the initial
    condition of ``Y`` is simply ``values["Y"]``. Unlike ``compile_ode_system``, a model with missing
    values is accepted; those symbols are listed in ``missing`` and must be given to ``simulate``.
    """

    def __init__(self, model_ir: ModelIR) -> None:
        self.model_ir = model_ir
        self.published: dict[str, float | None] = {
            **{p.symbol: p.value for p in model_ir.parameters},
            **{s.symbol: s.initial_value for s in model_ir.state_variables},
        }
        self.missing = [symbol for symbol, value in self.published.items() if value is None]
        self._compiled = compile_ode_system(_fill_missing_values(model_ir))

    @property
    def variables(self) -> list[str]:
        return self._compiled.state_order

    def simulate(self, values: dict[str, float], t_end: float, num_points: int = 600) -> Trajectory:
        """Integrate from the model's start time to `t_end`; `values` override the published ones."""
        merged = {**self.published, **values}
        if unset := [symbol for symbol, value in merged.items() if value is None]:
            raise SimulationError(f"No value given for: {', '.join(unset)}.")

        t_start = self.model_ir.time_span[0]
        if t_end <= t_start:
            raise SimulationError(f"The figure ends at t={t_end:g}, before the model starts at t={t_start:g}.")

        evaluations = 0

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            nonlocal evaluations
            evaluations += 1
            if evaluations > _MAX_RHS_EVALUATIONS:
                raise SimulationError("The ODE solver needed too many steps.")
            return self._compiled.rhs(t, y, merged)

        y0 = [merged[symbol] for symbol in self.variables]
        t_eval = np.linspace(t_start, t_end, num_points)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            try:
                # LSODA switches between stiff and non-stiff methods, which matters while a fit explores.
                solution = solve_ivp(rhs, (t_start, t_end), y0, method="LSODA", t_eval=t_eval, rtol=1e-6, atol=1e-9)
            except (ArithmeticError, TypeError) as exc:
                raise SimulationError(f"The ODE system could not be evaluated: {exc}") from exc
        if not solution.success or not np.all(np.isfinite(solution.y)) or float(np.max(np.abs(solution.y))) > 1e100:
            raise SimulationError(f"The ODE solver failed: {solution.message}")
        return Trajectory(t=solution.t, series=dict(zip(self.variables, solution.y)))


def _fill_missing_values(model_ir: ModelIR) -> ModelIR:
    """Copy the model with stand-in numbers, so its equations compile before every value is known."""
    filled = model_ir.model_copy(deep=True)
    for parameter in filled.parameters:
        if parameter.value is None:
            parameter.value = _PLACEHOLDER
    for state in filled.state_variables:
        if state.initial_value is None:
            state.initial_value = _PLACEHOLDER
    return filled
