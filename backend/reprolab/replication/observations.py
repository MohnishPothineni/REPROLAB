"""Published curves prepared for comparison, and their matching to model variables."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from reprolab.replication.simulator import Trajectory
from reprolab.schemas import AxisScale, DigitizedFigure, ModelIR

_FLAT_CURVE_FRACTION = 0.05  # A smaller range than this, relative to the figure, is mostly pixel error.
_START_TOLERANCE = 0.02
_MIN_POINTS = 5


class ReplicationError(ValueError):
    """Raised when a figure and a model cannot be compared."""


@dataclass(frozen=True)
class ObservedCurve:
    """A published curve. On a log axis `y` holds log10 values, so errors match what the eye sees."""

    curve_id: str
    label: str | None
    t: np.ndarray
    y: np.ndarray
    spread: float  # Range of y, kept above zero for flat curves; normalizes errors across curves.
    scale: AxisScale

    def residuals(self, trajectory: Trajectory, variable: str) -> np.ndarray:
        """Simulated minus published values at each digitized point."""
        return self.sample(trajectory, variable) - self.y

    def sample(self, trajectory: Trajectory, variable: str) -> np.ndarray:
        simulated = np.interp(self.t, trajectory.t, trajectory.series[variable])
        if self.scale == "linear":
            return simulated
        floor = 10.0 ** (self.y.min() - 3)  # Keeps log10 finite when a simulation touches zero.
        return np.log10(np.maximum(simulated, floor))

    def thinned(self, max_points: int) -> ObservedCurve:
        """Evenly drop points, for speed while fitting."""
        if len(self.t) <= max_points:
            return self
        keep = np.linspace(0, len(self.t) - 1, max_points).round().astype(int)
        return ObservedCurve(self.curve_id, self.label, self.t[keep], self.y[keep], self.spread, self.scale)


def load_observations(figure: DigitizedFigure, t_start: float) -> list[ObservedCurve]:
    """Convert digitized curves to arrays, dropping any points from before the model starts."""
    scale = figure.y_axis.scale
    arrays = []
    for curve in figure.curves:
        if len(curve.x) != len(curve.y):
            raise ReplicationError(f"{curve.curve_id} has {len(curve.x)} x values but {len(curve.y)} y values.")
        t, y = np.asarray(curve.x, dtype=float), np.asarray(curve.y, dtype=float)
        if scale == "log":
            t, y = t[y > 0], np.log10(y[y > 0])
        if len(t) == 0:
            continue
        # Digitized curves often begin a pixel early; snap those points to the start time.
        keep = t >= t_start - _START_TOLERANCE * np.ptp(t)
        if keep.sum() >= _MIN_POINTS:
            arrays.append((curve, np.maximum(t[keep], t_start), y[keep]))
    if not arrays:
        raise ReplicationError("The figure has no usable curves in the model's time range.")

    largest = max(np.ptp(y) if scale == "log" else np.abs(y).max() for _curve, _t, y in arrays)
    min_spread = max(_FLAT_CURVE_FRACTION * (largest or 1.0), 1e-12)
    return [
        ObservedCurve(curve.curve_id, curve.label, t, y, max(float(np.ptp(y)), min_spread), scale)
        for curve, t, y in arrays
    ]


def pin_assignments(curves: list[ObservedCurve], model_ir: ModelIR, requested: dict[str, str]) -> dict[str, str]:
    """Fix curve-to-variable pairs the user requested or that the figure's legend makes clear."""
    symbols = {state.symbol for state in model_ir.state_variables}
    curve_ids = {curve.curve_id for curve in curves}
    for curve_id, symbol in requested.items():
        if curve_id not in curve_ids:
            raise ReplicationError(f"Unknown curve '{curve_id}' in curve_assignment.")
        if symbol not in symbols:
            raise ReplicationError(f"Unknown state variable '{symbol}' in curve_assignment.")
    if len(set(requested.values())) < len(requested):
        raise ReplicationError("curve_assignment maps two curves to the same state variable.")

    pinned = dict(requested)
    for curve in curves:
        symbol = _match_label(curve.label, model_ir)
        if symbol and curve.curve_id not in pinned and symbol not in pinned.values():
            pinned[curve.curve_id] = symbol
    return pinned


def assign_curves(curves: list[ObservedCurve], trajectory: Trajectory, pinned: dict[str, str]) -> dict[str, str]:
    """Give each remaining curve the variable it fits best, using each variable at most once.

    With more curves than variables (for example, plotted raw data) the worst-fitting ones are left out.
    """
    free_curves = [curve for curve in curves if curve.curve_id not in pinned]
    free_variables = [variable for variable in trajectory.series if variable not in pinned.values()]
    if not free_curves or not free_variables:
        return dict(pinned)
    cost = [
        [
            float(np.mean(np.where(np.isfinite(r), np.clip(r, -1e6, 1e6), 1e6) ** 2))
            for variable in free_variables
            for r in (curve.residuals(trajectory, variable) / curve.spread,)
        ]
        for curve in free_curves
    ]
    rows, columns = linear_sum_assignment(cost)
    return {**pinned, **{free_curves[r].curve_id: free_variables[c] for r, c in zip(rows, columns)}}


def _match_label(label: str | None, model_ir: ModelIR) -> str | None:
    """Find the one state variable whose symbol or name equals a legend label."""
    if not label:
        return None
    states = model_ir.state_variables
    for normalize in (str.strip, _simplify):
        matches = [s.symbol for s in states if normalize(label) in (normalize(s.symbol), normalize(s.name))]
        if len(matches) == 1:
            return matches[0]
    return None


def _simplify(text: str) -> str:
    """Drop case, LaTeX braces, punctuation and a trailing ``(t)``."""
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\(t\)\s*$", "", text.lower()))
