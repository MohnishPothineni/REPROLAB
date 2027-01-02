"""Divergence debugger tests: plant a known error in a model and check that it is found."""

from __future__ import annotations

import pytest

from reprolab.benchmarks import get_benchmark_model
from reprolab.replication.divergence import diagnose_divergence
from reprolab.replication.simulator import SimulationError
from reprolab.schemas import DiagnosisReport, ModelIR, ReplicationRequest


def model_with(benchmark_id: str, **changes: float | None) -> ModelIR:
    """Copy a benchmark and replace the printed value of some parameters or initial conditions."""
    model = get_benchmark_model(benchmark_id)
    for parameter in model.parameters:
        if parameter.symbol in changes:
            parameter.value = changes[parameter.symbol]
    for state in model.state_variables:
        if state.symbol in changes:
            state.initial_value = changes[state.symbol]
    return model


@pytest.fixture
def diagnose(benchmark_figure):
    def run(benchmark_id: str, **changes: float | None) -> DiagnosisReport:
        model = model_with(benchmark_id, **changes)
        return diagnose_divergence(ReplicationRequest(model_ir=model, figure=benchmark_figure(benchmark_id)))

    return run


def corrected_values(report: DiagnosisReport) -> dict[str, float]:
    assert report.best is not None
    return {correction.symbol: correction.corrected_value for correction in report.best.corrections}


def test_model_that_already_fits_is_left_alone(diagnose) -> None:
    report = diagnose("seir_epidemic")
    assert report.status == "already_verified"
    assert report.best is None


def test_documented_unit_mismatch_is_diagnosed(diagnose) -> None:
    """The headline demo: a rate printed per hour in a model that runs in days."""
    report = diagnose("biomodels_unit_mismatch")
    assert report.status == "explained"
    assert report.baseline is not None and report.baseline.status == "divergent"
    assert report.corrected is not None and report.corrected.r_squared > 0.99
    assert corrected_values(report) == {"k_deg": pytest.approx(0.48)}
    assert report.best.corrections[0].cause == "unit_mismatch"
    assert "hours/days" in report.summary
    assert report.best.fit_history, "the UI replays these steps"


@pytest.mark.parametrize(
    ("benchmark_id", "symbol", "printed", "truth", "cause"),
    [
        ("seir_epidemic", "beta", 0.042, 0.42, "decimal_typo"),
        ("seir_epidemic", "gamma", 0.16, 0.1, "misprinted_value"),
        ("seir_epidemic", "I", 50.0, 5.0, "decimal_typo"),
        ("pk_two_compartment", "k_12", 3.5, 0.35, "decimal_typo"),
        ("lotka_volterra_oscillator", "delta", 0.2, 0.02, "decimal_typo"),
    ],
)
def test_single_wrong_value_is_found(diagnose, benchmark_id, symbol, printed, truth, cause) -> None:
    report = diagnose(benchmark_id, **{symbol: printed})
    assert report.status == "explained"
    assert corrected_values(report) == {symbol: pytest.approx(truth, rel=0.02)}
    correction = report.best.corrections[0]
    assert correction.cause == cause
    assert correction.published_value == printed


@pytest.mark.parametrize(
    ("benchmark_id", "truth"),
    [
        ("seir_epidemic", {"sigma": 0.2}),
        ("lotka_volterra_oscillator", {"Prey": 40.0}),
        ("pk_two_compartment", {"k_a": 0.8, "k_12": 0.35}),
    ],
)
def test_missing_values_are_recovered(diagnose, benchmark_id, truth) -> None:
    report = diagnose(benchmark_id, **dict.fromkeys(truth))
    assert report.status == "explained"
    assert report.baseline is None
    assert corrected_values(report) == pytest.approx(truth, rel=0.02)
    assert {correction.cause for correction in report.best.corrections} == {"missing_value"}
    assert report.best.fit_history[-1].r_squared > report.best.fit_history[0].r_squared


def test_missing_initial_condition_and_unit_mismatch_together(diagnose) -> None:
    report = diagnose("biomodels_unit_mismatch", Y=None)
    values = corrected_values(report)
    assert values["k_deg"] == pytest.approx(0.48)
    assert values["Y"] == pytest.approx(0.0, abs=0.5)
    causes = {correction.symbol: correction.cause for correction in report.best.corrections}
    assert causes == {"k_deg": "unit_mismatch", "Y": "missing_value"}


def test_indistinguishable_explanations_are_disclosed(diagnose) -> None:
    """SEIR dynamics depend only on beta/N, so no figure can tell a wrong beta from a wrong N."""
    report = diagnose("seir_epidemic", beta=0.042)
    rivals = {correction.symbol for rival in report.alternatives for correction in rival.corrections}
    assert rivals == {"N"}
    assert "cannot rule out" in report.summary


def test_unexplained_divergence_is_not_called_solved(diagnose) -> None:
    report = diagnose("lotka_volterra_oscillator", alpha=0.5, gamma=1.5)
    assert report.status == "unresolved"
    assert report.best is not None and not report.best.reproduces_figure
    assert "No single change" in report.summary


def test_overrides_count_as_the_published_values(benchmark_figure) -> None:
    request = ReplicationRequest(
        model_ir=get_benchmark_model("biomodels_unit_mismatch"),
        figure=benchmark_figure("biomodels_unit_mismatch"),
        parameter_overrides={"k_deg": 0.48},
    )
    assert diagnose_divergence(request).status == "already_verified"


def test_missing_values_with_zero_duration_figure_raises_simulation_error(exact_figure) -> None:
    import numpy as np

    model = model_with("biomodels_unit_mismatch", Y=None)
    figure = exact_figure(np.zeros(10), {"c1": np.zeros(10)})
    with pytest.raises(SimulationError, match="before the model starts"):
        diagnose_divergence(ReplicationRequest(model_ir=model, figure=figure))


def test_all_zero_curves_with_missing_ic_do_not_crash(exact_figure) -> None:
    import math
    import numpy as np

    model = model_with("biomodels_unit_mismatch", Y=None)
    figure = exact_figure(np.linspace(0.0, 10.0, 20), {"c1": np.zeros(20)}, labels={"c1": "Y"})
    report = diagnose_divergence(ReplicationRequest(model_ir=model, figure=figure))
    assert report.best is not None
    assert math.isfinite(report.best.r_squared)
    assert math.isfinite(report.best.nrmse)
