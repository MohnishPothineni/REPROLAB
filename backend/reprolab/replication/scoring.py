"""Replication scoring: how closely a simulation reproduces the published curves."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from reprolab.digitizer.axes import values_to_pixels
from reprolab.replication.observations import (
    ObservedCurve,
    ReplicationError,
    assign_curves,
    load_observations,
    pin_assignments,
)
from reprolab.replication.simulator import Simulator, Trajectory
from reprolab.schemas import CurveScore, DigitizedFigure, ReplicationReport, ReplicationRequest

VERIFIED_MIN_R_SQUARED = 0.95
_PEAK_PROMINENCE = 0.05
_PEAK_TOP_FRACTION = 0.005
_RIVAL_PEAK_FRACTION = 0.05


@dataclass(frozen=True)
class Fit:
    """Goodness of fit. Each curve is normalized by its own range, so small curves count equally."""

    r_squared: float
    nrmse: float
    worst_r_squared: float

    @property
    def is_verified(self) -> bool:
        """Every curve has to match; a good average must not hide one bad curve."""
        return self.worst_r_squared >= VERIFIED_MIN_R_SQUARED


def measure_fit(curves: list[ObservedCurve], trajectory: Trajectory, assignment: dict[str, str]) -> Fit:
    """Score all assigned curves together."""
    error_sum = variation_sum = 0.0
    count = 0
    per_curve = []
    for curve in curves:
        if curve.curve_id not in assignment:
            continue
        errors, variation = _normalized_sums(curve, curve.residuals(trajectory, assignment[curve.curve_id]))
        per_curve.append(1.0 - errors / variation)
        error_sum += errors
        variation_sum += variation
        count += len(curve.t)
    return Fit(
        r_squared=1.0 - error_sum / variation_sum,
        nrmse=float(np.sqrt(error_sum / count)),
        worst_r_squared=min(per_curve),
    )


def score_replication(request: ReplicationRequest) -> ReplicationReport:
    """Simulate the model and compare it with the digitized figure."""
    simulator = Simulator(request.model_ir)
    values = merge_overrides(simulator, request.parameter_overrides, request.initial_overrides)
    curves = load_observations(request.figure, request.model_ir.time_span[0])
    pinned = pin_assignments(curves, request.model_ir, request.curve_assignment)
    trajectory = simulator.simulate(values, latest_time(curves))
    return build_report(request.figure, curves, trajectory, assign_curves(curves, trajectory, pinned))


def merge_overrides(simulator: Simulator, parameters: dict[str, float], initials: dict[str, float]) -> dict[str, float]:
    """Combine both override dicts into one, rejecting symbols the model does not define."""
    variables = set(simulator.variables)
    unknown = [s for s in parameters if s in variables or s not in simulator.published]
    unknown += [s for s in initials if s not in variables]
    if unknown:
        raise ReplicationError(f"Overrides name unknown symbols: {', '.join(sorted(unknown))}.")
    return {**parameters, **initials}


def latest_time(curves: list[ObservedCurve]) -> float:
    return float(max(curve.t.max() for curve in curves))


def build_report(
    figure: DigitizedFigure, curves: list[ObservedCurve], trajectory: Trajectory, assignment: dict[str, str]
) -> ReplicationReport:
    fit = measure_fit(curves, trajectory, assignment)
    skipped = [curve.curve_id for curve in curves if curve.curve_id not in assignment]
    return ReplicationReport(
        status="verified" if fit.is_verified else "divergent",
        r_squared=fit.r_squared,
        nrmse=fit.nrmse,
        curves=[
            _score_curve(figure, curve, trajectory, assignment[curve.curve_id])
            for curve in curves
            if curve.curve_id in assignment
        ],
        warnings=[f"Not scored, no matching state variable: {', '.join(skipped)}."] if skipped else [],
    )


def _normalized_sums(curve: ObservedCurve, residuals: np.ndarray) -> tuple[float, float]:
    """Sum of squared errors and of squared variation, in units of the curve's spread.

    A flat curve has almost no variation, which would make R² meaningless. The floor treats it as
    a line sweeping its (minimum) spread evenly, whose variance is spread² / 12.
    """
    errors = float(np.sum((residuals / curve.spread) ** 2))
    variation = float(np.sum(((curve.y - curve.y.mean()) / curve.spread) ** 2))
    is_flat = np.ptp(curve.y) < curve.spread
    return errors, max(variation, len(curve.y) / 12) if is_flat else variation


def _score_curve(figure: DigitizedFigure, curve: ObservedCurve, trajectory: Trajectory, variable: str) -> CurveScore:
    residuals = curve.residuals(trajectory, variable)
    errors, variation = _normalized_sums(curve, residuals)
    rmse = float(np.sqrt(np.mean(residuals**2)))

    observed_peak = _main_peak_time(curve.t, curve.y)
    simulated_peak = None
    if observed_peak is not None:
        simulated_peak = _nearest_main_peak(trajectory.t, trajectory.series[variable], observed_peak)
    return CurveScore(
        curve_id=curve.curve_id,
        variable=variable,
        r_squared=1.0 - errors / variation,
        rmse=rmse,
        nrmse=rmse / curve.spread,
        observed_peak_time=observed_peak,
        simulated_peak_time=simulated_peak,
        peak_time_error=None if simulated_peak is None else abs(simulated_peak - observed_peak),
        overlay_pixels=_overlay(figure, trajectory, variable),
    )


def _main_peaks(y: np.ndarray) -> np.ndarray:
    """Indices of interior peaks that are about as high as the curve ever gets.

    Oscillations repeat the same peak, and noise decides which repeat is the highest in the figure.
    """
    span = np.ptp(y)
    if span == 0:
        return np.array([], dtype=int)
    peaks, _properties = find_peaks(y, prominence=_PEAK_PROMINENCE * span)
    return peaks[y[peaks] >= y.max() - _RIVAL_PEAK_FRACTION * span]


def _main_peak_time(t: np.ndarray, y: np.ndarray) -> float | None:
    """Time of the highest interior peak, or None when the curve has none.

    A digitized peak is a few pixels of plateau, so its middle is used instead of its first pixel.
    """
    peaks = _main_peaks(y)
    if len(peaks) == 0:
        return None
    highest = peaks[np.argmax(y[peaks])]
    below_top = np.flatnonzero(y < y[highest] - _PEAK_TOP_FRACTION * np.ptp(y))
    position = np.searchsorted(below_top, highest)
    return float((t[below_top[position - 1] + 1] + t[below_top[position] - 1]) / 2)


def _nearest_main_peak(t: np.ndarray, y: np.ndarray, target: float) -> float | None:
    """The simulated main peak closest in time to `target`."""
    peaks = _main_peaks(y)
    return float(t[peaks[np.argmin(np.abs(t[peaks] - target))]]) if len(peaks) else None


def _overlay(figure: DigitizedFigure, trajectory: Trajectory, variable: str) -> list[tuple[float, float]]:
    """Simulated curve in image pixels, limited to the plot's width."""
    x = values_to_pixels(figure.x_axis, trajectory.t)
    y = values_to_pixels(figure.y_axis, trajectory.series[variable])
    visible = np.isfinite(x) & np.isfinite(y) & (x >= figure.frame.left) & (x <= figure.frame.right)
    return [(float(px), float(py)) for px, py in zip(x[visible], y[visible])]
