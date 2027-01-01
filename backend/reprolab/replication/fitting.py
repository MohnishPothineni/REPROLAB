"""Inverse optimization: find the values that make the simulation match the figure."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from scipy.stats import qmc

from reprolab.replication.observations import ObservedCurve, assign_curves
from reprolab.replication.scoring import Fit, latest_time, measure_fit
from reprolab.replication.simulator import SimulationError, Simulator

DIGITIZATION_NOISE = 0.005  # An NRMSE below this is pixel error, not evidence against a fit.

_MAX_START_COMBINATIONS = 64
_POLISHED_STARTS = 3
_MAX_ASSIGNMENT_ROUNDS = 3
_MAX_RESIDUAL = 100.0  # Caps runaway simulations, in units of each curve's range.
_FIT_POINTS_PER_CURVE = 150


@dataclass(frozen=True)
class FreeValue:
    """One unknown the optimizer may change, with starting guesses in data units.

    Rates can be wrong by orders of magnitude, so `log_scale` searches their logarithm instead.
    """

    symbol: str
    starts: tuple[float, ...]
    lower: float
    upper: float
    log_scale: bool
    sign: float = 1.0

    def encode(self, value: float) -> float:
        return float(np.log10(value * self.sign)) if self.log_scale else value

    def decode(self, position: float) -> float:
        return self.sign * 10.0**position if self.log_scale else position

    @property
    def encoded_bounds(self) -> tuple[float, float]:
        if not self.log_scale:
            return self.lower, self.upper
        return float(np.log10(self.lower)), float(np.log10(self.upper))

    @property
    def step_scale(self) -> float:
        return 1.0 if self.log_scale else self.upper - self.lower


@dataclass(frozen=True)
class FitResult:
    values: dict[str, float]
    fit: Fit
    history: list[tuple[dict[str, float], float]] = field(default_factory=list)


class FigureFitter:
    """Fits chosen model values to one figure's curves."""

    def __init__(
        self, simulator: Simulator, curves: list[ObservedCurve], pinned: dict[str, str], values: dict[str, float]
    ) -> None:
        self._simulator = simulator
        self._curves = [curve.thinned(_FIT_POINTS_PER_CURVE) for curve in curves]
        self._pinned = pinned
        self._values = values
        self._t_end = latest_time(curves)

    def evaluate(self, values: dict[str, float]) -> Fit | None:
        """Score fixed values; None when the model cannot be simulated with them."""
        try:
            trajectory = self._simulator.simulate({**self._values, **values}, self._t_end)
        except SimulationError:
            return None
        return measure_fit(self._curves, trajectory, assign_curves(self._curves, trajectory, self._pinned))

    def fit(self, free: list[FreeValue], fixed: dict[str, float] | None = None) -> FitResult | None:
        """Screen many starting points, then refine the most promising. None if nothing simulates."""
        fixed = fixed or {}
        screened = []
        for start in _start_points(free):
            if quality := self.evaluate({**fixed, **_decode(free, start)}):
                screened.append((quality.nrmse, start))
        screened.sort(key=lambda pair: pair[0])

        best: FitResult | None = None
        for _nrmse, start in screened[:_POLISHED_STARTS]:
            result = self._refine(free, start, fixed)
            if result and (best is None or result.fit.nrmse < best.fit.nrmse):
                best = result
            if best and best.fit.nrmse < DIGITIZATION_NOISE:
                break
        return best

    def _refine(self, free: list[FreeValue], start: np.ndarray, fixed: dict[str, float]) -> FitResult | None:
        """Least squares from one start, re-matching curves to variables until the matching settles."""
        position = start
        path = [start]
        assignment = self._assign({**fixed, **_decode(free, position)})
        for _round in range(_MAX_ASSIGNMENT_ROUNDS):
            position = self._least_squares(free, position, fixed, assignment, path)
            updated = self._assign({**fixed, **_decode(free, position)})
            if updated == assignment:
                break
            assignment = updated

        history = []
        for point in path:
            values = _decode(free, point)
            if quality := self.evaluate({**fixed, **values}):
                history.append((values, quality.r_squared))
        final = {**fixed, **_decode(free, position)}
        quality = self.evaluate(final)
        return FitResult(final, quality, history) if quality else None

    def _assign(self, values: dict[str, float]) -> dict[str, str]:
        try:
            trajectory = self._simulator.simulate({**self._values, **values}, self._t_end)
        except SimulationError:
            return {}
        return assign_curves(self._curves, trajectory, self._pinned)

    def _least_squares(
        self,
        free: list[FreeValue],
        start: np.ndarray,
        fixed: dict[str, float],
        assignment: dict[str, str],
        path: list[np.ndarray],
    ) -> np.ndarray:
        matched = [curve for curve in self._curves if curve.curve_id in assignment]
        if not matched:
            return start

        def residuals(position: np.ndarray) -> np.ndarray:
            values = {**self._values, **fixed, **_decode(free, position)}
            try:
                trajectory = self._simulator.simulate(values, self._t_end)
            except SimulationError:
                return np.full(sum(len(curve.t) for curve in matched), _MAX_RESIDUAL)
            stacked = np.concatenate(
                [curve.residuals(trajectory, assignment[curve.curve_id]) / curve.spread for curve in matched]
            )
            return np.clip(stacked, -_MAX_RESIDUAL, _MAX_RESIDUAL)

        def record(intermediate_result: OptimizeResult) -> None:
            path.append(intermediate_result.x.copy())

        lower, upper = np.array([value.encoded_bounds for value in free]).T
        return least_squares(
            residuals,
            np.clip(start, lower, upper),
            bounds=(lower, upper),
            x_scale=[value.step_scale for value in free],
            diff_step=1e-4,  # Well above the ODE solver's own error.
            ftol=1e-5,
            xtol=1e-5,
            max_nfev=30,
            callback=record,
        ).x


def _decode(free: list[FreeValue], position: np.ndarray) -> dict[str, float]:
    return {value.symbol: value.decode(float(p)) for value, p in zip(free, position)}


def _start_points(free: list[FreeValue]) -> list[np.ndarray]:
    """Every combination of starting guesses, or an even sample when there are too many."""
    guesses = [[value.encode(start) for start in value.starts] for value in free]
    if np.prod([len(options) for options in guesses], dtype=float) <= _MAX_START_COMBINATIONS or len(free) == 1:
        return [np.array(point) for point in itertools.product(*guesses)]
    sample = qmc.Sobol(d=len(free), rng=0).random(_MAX_START_COMBINATIONS)
    return [np.array([options[int(u * len(options))] for u, options in zip(row, guesses)]) for row in sample]
