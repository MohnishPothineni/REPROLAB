"""Divergence debugger: explain why a model does not reproduce its own published figure.

Each hypothesis is a small, specific change to the published values. The simplest change that fits the
figure about as well as any other is reported, and equally good rivals are listed as alternatives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from reprolab.math_compiler.validator import extract_canonical_time_unit, validate_model_ir
from reprolab.replication.fitting import DIGITIZATION_NOISE, FigureFitter, FitResult, FreeValue
from reprolab.replication.observations import assign_curves, load_observations, pin_assignments
from reprolab.replication.scoring import build_report, latest_time, merge_overrides
from reprolab.replication.simulator import SimulationError, Simulator
from reprolab.schemas import (
    DiagnosisReport,
    DivergenceCause,
    DivergenceHypothesis,
    FitStep,
    ReplicationReport,
    ReplicationRequest,
    ValueCorrection,
)

_TIME_FACTORS = {
    60.0: "a seconds/minutes or minutes/hours mix-up",
    24.0: "an hours/days mix-up",
    7.0: "a days/weeks mix-up",
    1440.0: "a minutes/days mix-up",
    3600.0: "a seconds/hours mix-up",
    365.0: "a days/years mix-up",
}
_DECIMAL_FACTORS = (10.0, 100.0, 1000.0)
_FACTOR_TOLERANCE = 0.03
_EQUALLY_GOOD_RATIO = 2.0
_SIMPLICITY: tuple[DivergenceCause, ...] = ("missing_value", "unit_mismatch", "decimal_typo", "misprinted_value")
_MAX_ALTERNATIVES = 3


@dataclass(frozen=True)
class _Candidate:
    hypothesis: DivergenceHypothesis
    values: dict[str, float]

    @property
    def simplicity(self) -> tuple[int, int, float]:
        """Sort key: fewest changes first, then the most specific cause, then the closest fit."""
        causes = [_SIMPLICITY.index(c.cause) for c in self.hypothesis.corrections]
        return len(causes), max(causes), self.hypothesis.nrmse


def diagnose_divergence(request: ReplicationRequest) -> DiagnosisReport:
    """Score the published model and, if it diverges, search for the value that explains it."""
    return _Diagnosis(request).run()


class _Diagnosis:
    def __init__(self, request: ReplicationRequest) -> None:
        self._request = request
        self._simulator = Simulator(request.model_ir)
        self._given = merge_overrides(self._simulator, request.parameter_overrides, request.initial_overrides)
        self._curves = load_observations(request.figure, request.model_ir.time_span[0])
        if latest_time(self._curves) <= request.model_ir.time_span[0]:
            raise SimulationError(
                f"The figure ends at t={latest_time(self._curves):g}, before the model starts at t={request.model_ir.time_span[0]:g}."
            )
        self._pinned = pin_assignments(self._curves, request.model_ir, request.curve_assignment)
        self._fitter = FigureFitter(self._simulator, self._curves, self._pinned, self._given)
        self._published = {**self._simulator.published, **self._given}
        self._missing = [symbol for symbol, value in self._published.items() if value is None]
        self._units = {
            **{p.symbol: p.unit for p in request.model_ir.parameters},
            **{s.symbol: s.unit for s in request.model_ir.state_variables},
        }

    def run(self) -> DiagnosisReport:
        baseline = None if self._missing else self._report({})
        if baseline and baseline.status == "verified":
            return DiagnosisReport(
                status="already_verified",
                summary="The published values already reproduce the figure.",
                baseline=baseline,
            )

        candidates = self._search()
        if not candidates:
            return DiagnosisReport(
                status="unresolved", summary="No change to a single value made the model solvable.", baseline=baseline
            )
        best, alternatives = _rank(candidates)
        return DiagnosisReport(
            status="explained" if best.hypothesis.reproduces_figure else "unresolved",
            summary=_summarize(best.hypothesis, alternatives),
            baseline=baseline,
            best=best.hypothesis,
            alternatives=alternatives,
            corrected=self._report(best.values),
        )

    def _report(self, values: dict[str, float]) -> ReplicationReport | None:
        try:
            trajectory = self._simulator.simulate({**self._given, **values}, latest_time(self._curves))
        except SimulationError:
            return None
        assignment = assign_curves(self._curves, trajectory, self._pinned)
        return build_report(self._request.figure, self._curves, trajectory, assignment)

    def _search(self) -> list[_Candidate]:
        """Try the cheapest explanations first; fit single values only if those fall short."""
        missing = [self._free_missing(symbol) for symbol in self._missing]
        conversions = self._unit_conversions()

        candidates = []
        if missing:
            candidates.append(self._try(missing, {}))
        for symbol, value in conversions.items():
            candidates.append(self._try(missing, {symbol: value}))
        if len(conversions) > 1:
            candidates.append(self._try(missing, conversions))
        if missing and any(c and c.hypothesis.reproduces_figure for c in candidates):
            return [c for c in candidates if c]  # Extra free values could only overfit.

        for symbol, value in self._published.items():
            if value is not None:
                candidates.append(self._try([*missing, self._free_published(symbol, value)], {}))
        return [c for c in candidates if c]

    def _try(self, free: list[FreeValue], fixed: dict[str, float]) -> _Candidate | None:
        if free:
            result = self._fitter.fit(free, fixed)
        else:
            quality = self._fitter.evaluate(fixed)
            result = FitResult(fixed, quality) if quality else None
        if result is None:
            return None
        result = self._snap_to_known_factors(result)
        hypothesis = DivergenceHypothesis(
            corrections=[self._explain(symbol, value) for symbol, value in result.values.items()],
            r_squared=result.fit.r_squared,
            nrmse=result.fit.nrmse,
            reproduces_figure=result.fit.is_verified,
            fit_history=[FitStep(values={**fixed, **values}, r_squared=r2) for values, r2 in result.history],
        )
        return _Candidate(hypothesis, result.values)

    def _unit_conversions(self) -> dict[str, float]:
        """Values of the parameters whose printed unit disagrees with the time axis, converted to it."""
        report, _equations, _jacobian = validate_model_ir(self._request.model_ir)
        model_unit = extract_canonical_time_unit(self._request.model_ir.time_unit)
        conversions = {}
        for issue in report.issues:
            value = self._published.get(issue.symbol) if issue.symbol else None
            if issue.code != "UNIT_MISMATCH" or value is None or issue.symbol in self._given:
                continue
            parameter_unit = extract_canonical_time_unit(self._units[issue.symbol])
            if model_unit and parameter_unit:
                conversions[issue.symbol] = value * model_unit[1] / parameter_unit[1]
        return conversions

    def _free_missing(self, symbol: str) -> FreeValue:
        if symbol in self._simulator.variables:
            return self._free_initial(symbol, None)
        # With nothing printed, search rates from "barely acts during the plot" to "acts instantly".
        duration = latest_time(self._curves) - self._request.model_ir.time_span[0]
        return FreeValue(
            symbol,
            starts=tuple(np.geomspace(1e-3, 1e3, 13) * 10 / duration),
            lower=1e-8 / duration,
            upper=1e8 / duration,
            log_scale=True,
        )

    def _free_published(self, symbol: str, value: float) -> FreeValue:
        if symbol in self._simulator.variables:
            return self._free_initial(symbol, value)
        if value == 0:
            return self._free_missing(symbol)
        size = abs(value)
        factors = {*_TIME_FACTORS, *_DECIMAL_FACTORS}
        factors |= {1 / factor for factor in factors} | set(np.geomspace(0.2, 5, 9))
        return FreeValue(
            symbol,
            starts=tuple(value * factor for factor in sorted(factors)),
            lower=size * 1e-5,
            upper=size * 1e5,
            log_scale=True,
            sign=math.copysign(1.0, value),
        )

    def _free_initial(self, symbol: str, value: float | None) -> FreeValue:
        """Initial conditions may be zero, so search them linearly on the scale of the figure."""
        levels = [10.0**c.y if c.scale == "log" else c.y for c in self._curves]
        largest = max(float(np.abs(level).max()) for level in levels)
        largest = max(largest, abs(value or 0.0), 1.0)
        may_be_negative = (value or 0.0) < 0 or min(float(level.min()) for level in levels) < -0.05 * largest
        starts = {0.0, 0.01 * largest, 0.1 * largest, 0.3 * largest, 0.6 * largest, largest}
        starts |= {float(level[0]) for level in levels}
        lower = -10 * largest if may_be_negative else 0.0
        return FreeValue(
            symbol,
            starts=tuple(sorted({max(start, lower) for start in starts})),
            lower=lower,
            upper=10 * largest,
            log_scale=False,
        )

    def _snap_to_known_factors(self, result: FitResult) -> FitResult:
        """Replace a fitted value by the exact known factor it sits next to, if the fit stays as good."""
        snapped = dict(result.values)
        for symbol, value in result.values.items():
            published = self._published[symbol]
            if published and (factor := _known_factor(value / published, symbol in self._simulator.variables)):
                snapped[symbol] = published * factor
        if snapped == result.values:
            return result
        quality = self._fitter.evaluate(snapped)
        if quality is None or quality.nrmse > _equally_good_limit(result.fit.nrmse):
            return result
        return FitResult(snapped, quality, result.history)

    def _explain(self, symbol: str, value: float) -> ValueCorrection:
        published = self._published[symbol]
        is_initial = symbol in self._simulator.variables
        name = (
            f"{symbol}({self._request.model_ir.time_variable}={self._request.model_ir.time_span[0]:g})"
            if is_initial
            else symbol
        )
        cause: DivergenceCause = "misprinted_value"
        if published is None:
            cause = "missing_value"
            explanation = f"The paper gives no value for {name}; the figure implies {value:.4g}."
        elif published and (factor := _known_factor(value / published, is_initial)):
            size = max(factor, 1 / factor)
            direction = "larger" if factor > 1 else "smaller"
            if any(math.isclose(size, decimal) for decimal in _DECIMAL_FACTORS):
                cause = "decimal_typo"
                reason = "a misplaced decimal point or a unit-prefix error"
            else:
                cause = "unit_mismatch"
                reason = next(text for known, text in _TIME_FACTORS.items() if math.isclose(size, known))
            explanation = (
                f"The figure implies {name} = {value:.4g}, {size:g}x {direction} than the printed "
                f"{published:.4g}. That is consistent with {reason}."
            )
        else:
            explanation = f"The figure implies {name} = {value:.4g}, but the paper prints {published:.4g}."
        return ValueCorrection(
            symbol=symbol,
            kind="initial_condition" if is_initial else "parameter",
            cause=cause,
            published_value=published,
            corrected_value=value,
            unit=self._units[symbol],
            explanation=explanation,
        )


def _known_factor(ratio: float, is_initial: bool) -> float | None:
    """The recognizable conversion or decimal factor within tolerance of `ratio`, if any.

    Time units only affect rates, so they never explain a wrong initial condition.
    """
    factors = _DECIMAL_FACTORS if is_initial else (*_DECIMAL_FACTORS, *_TIME_FACTORS)
    for factor in factors:
        for candidate in (factor, 1 / factor):
            if math.isclose(ratio, candidate, rel_tol=_FACTOR_TOLERANCE):
                return candidate
    return None


def _equally_good_limit(nrmse: float) -> float:
    return max(_EQUALLY_GOOD_RATIO * nrmse, DIGITIZATION_NOISE)


def _rank(candidates: list[_Candidate]) -> tuple[_Candidate, list[DivergenceHypothesis]]:
    """Pick the simplest of the near-best fits; the others that change different symbols are rivals."""
    limit = _equally_good_limit(min(c.hypothesis.nrmse for c in candidates))
    close = sorted((c for c in candidates if c.hypothesis.nrmse <= limit), key=lambda c: c.simplicity)
    best = _with_fit_history(close[0], candidates)
    seen = {frozenset(best.values)}
    rivals = []
    for candidate in close[1:]:
        if frozenset(candidate.values) not in seen:
            seen.add(frozenset(candidate.values))
            rivals.append(candidate.hypothesis)
    return best, rivals[:_MAX_ALTERNATIVES]


def _with_fit_history(best: _Candidate, candidates: list[_Candidate]) -> _Candidate:
    """Give an exact unit conversion the history of the free fit that independently found the same symbol."""
    if best.hypothesis.fit_history:
        return best
    for candidate in candidates:
        if candidate.values.keys() == best.values.keys() and candidate.hypothesis.fit_history:
            history = candidate.hypothesis.fit_history
            return replace(best, hypothesis=best.hypothesis.model_copy(update={"fit_history": history}))
    return best


def _summarize(best: DivergenceHypothesis, alternatives: list[DivergenceHypothesis]) -> str:
    if not best.reproduces_figure:
        symbols = ", ".join(c.symbol for c in best.corrections)
        return (
            f"No single change reproduces the figure. The closest was adjusting {symbols} "
            f"(R² = {best.r_squared:.3f}); the equations or several values may differ."
        )
    summary = " ".join(c.explanation for c in best.corrections)
    if alternatives:
        rivals = "; ".join(" and ".join(c.symbol for c in rival.corrections) for rival in alternatives)
        summary += f" The figure alone cannot rule out a change to {rivals} instead."
    return summary
