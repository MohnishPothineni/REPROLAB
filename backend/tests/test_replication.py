"""Tests for simulation, curve matching and replication scoring, using exact synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from reprolab.benchmarks import get_benchmark_model
from reprolab.math_compiler.compiler import ModelCompilationError
from reprolab.replication.observations import ReplicationError, assign_curves, load_observations
from reprolab.replication.scoring import score_replication
from reprolab.replication.simulator import SimulationError, Simulator, Trajectory
from reprolab.schemas import EquationSpec, ModelIR, PaperMetadata, ParameterSpec, ReplicationRequest, StateVariable

T = np.linspace(0, 10, 200)


def make_model(equations: dict[str, str], initials: dict[str, float | None], **params: float | None) -> ModelIR:
    return ModelIR(
        paper=PaperMetadata(title="Test model"),
        time_span=(0.0, 10.0),
        state_variables=[StateVariable(symbol=s, name=f"{s} level", initial_value=v) for s, v in initials.items()],
        parameters=[ParameterSpec(symbol=s, name=s, value=v) for s, v in params.items()],
        equations=[EquationSpec(target_variable=s, rhs_latex=rhs) for s, rhs in equations.items()],
    )


@pytest.fixture
def two_decays() -> ModelIR:
    return make_model({"A": "-a A", "B": "-b B"}, {"A": 80.0, "B": 40.0}, a=0.5, b=0.1)


def exact_a() -> np.ndarray:
    return 80 * np.exp(-0.5 * T)


def exact_b() -> np.ndarray:
    return 40 * np.exp(-0.1 * T)


# --- Simulator ---


def test_simulation_matches_the_analytic_solution(two_decays) -> None:
    result = Simulator(two_decays).simulate({"a": 0.2, "B": 10.0}, t_end=5.0)
    assert result.series["A"] == pytest.approx(80 * np.exp(-0.2 * result.t), rel=1e-4)
    assert result.series["B"] == pytest.approx(10 * np.exp(-0.1 * result.t), rel=1e-4)


def test_missing_values_are_listed_and_must_be_supplied() -> None:
    model = make_model({"A": "-a A"}, {"A": None}, a=None)
    simulator = Simulator(model)
    assert sorted(simulator.missing) == ["A", "a"]
    with pytest.raises(SimulationError, match="No value given"):
        simulator.simulate({"a": 1.0}, t_end=1.0)
    assert simulator.simulate({"a": 1.0, "A": 2.0}, t_end=1.0).series["A"][0] == pytest.approx(2.0)
    assert model.parameters[0].value is None, "the caller's model must not be modified"


def test_finite_time_blow_up_raises_instead_of_hanging() -> None:
    with pytest.raises(SimulationError):
        Simulator(make_model({"A": "a A^2"}, {"A": 1.0}, a=1.0)).simulate({}, t_end=10.0)


def test_overflow_scale_trajectory_is_rejected_and_assign_curves_clips_cost(two_decays, exact_figure) -> None:
    with pytest.raises(SimulationError):
        Simulator(make_model({"A": "400 A"}, {"A": 1.0})).simulate({}, t_end=1.0)
    curves = load_observations(exact_figure(T, {"c1": exact_a(), "c2": exact_b()}), t_start=0.0)
    huge = Trajectory(t=T, series={"A": np.full_like(T, 1e200), "B": np.full_like(T, 1e200)})
    assignment = assign_curves(curves, huge, {})
    assert set(assignment.keys()) == {"c1", "c2"}


def test_figure_ending_before_the_model_starts_is_rejected(two_decays) -> None:
    with pytest.raises(SimulationError, match="before the model starts"):
        Simulator(two_decays).simulate({}, t_end=0.0)


def test_structurally_invalid_model_is_rejected() -> None:
    with pytest.raises(ModelCompilationError):
        Simulator(make_model({"A": "-undeclared A"}, {"A": 1.0}))


# --- Scoring ---


def test_exact_data_is_verified(two_decays, exact_figure) -> None:
    figure = exact_figure(T, {"c1": exact_b(), "c2": exact_a()})
    report = score_replication(ReplicationRequest(model_ir=two_decays, figure=figure))
    assert report.status == "verified"
    assert report.r_squared == pytest.approx(1.0, abs=1e-5)
    assert {score.curve_id: score.variable for score in report.curves} == {"c1": "B", "c2": "A"}


def test_rmse_and_nrmse_of_a_constant_offset(two_decays, exact_figure) -> None:
    figure = exact_figure(T, {"c1": exact_a() + 2.0})
    score = score_replication(ReplicationRequest(model_ir=two_decays, figure=figure)).curves[0]
    assert score.rmse == pytest.approx(2.0, rel=1e-2)
    assert score.nrmse == pytest.approx(2.0 / np.ptp(exact_a()), rel=1e-2)


def test_one_bad_curve_blocks_verification(exact_figure) -> None:
    symbols = [f"V{index}" for index in range(5)]
    model = make_model(
        {s: f"-k{s} {s}" for s in symbols}, {s: 50.0 for s in symbols}, **{f"k{s}": 0.3 for s in symbols}
    )
    curves = {s: 50 * np.exp(-0.3 * T) for s in symbols[:4]} | {"V4": 50 * np.exp(-0.5 * T)}
    report = score_replication(
        ReplicationRequest(model_ir=model, figure=exact_figure(T, curves), curve_assignment={s: s for s in symbols})
    )
    assert report.r_squared > 0.95
    assert report.status == "divergent"


def test_flat_curve_scores_well_despite_pixel_noise(exact_figure) -> None:
    model = make_model({"A": "-a A", "F": "0 a"}, {"A": 80.0, "F": 30.0}, a=0.5)
    noise = 0.1 * np.sin(40 * T)
    close = exact_figure(T, {"A": exact_a(), "F": 30.0 + noise}, labels={"A": "A", "F": "F"})
    assert score_replication(ReplicationRequest(model_ir=model, figure=close)).status == "verified"
    shifted = exact_figure(T, {"A": exact_a(), "F": 40.0 + noise}, labels={"A": "A", "F": "F"})
    assert score_replication(ReplicationRequest(model_ir=model, figure=shifted)).status == "divergent"


def test_log_axis_is_scored_in_decades(two_decays, exact_figure) -> None:
    figure = exact_figure(T, {"c1": 2 * exact_a()}, labels={"c1": "A"}, y_scale="log")
    score = score_replication(ReplicationRequest(model_ir=two_decays, figure=figure)).curves[0]
    assert score.rmse == pytest.approx(np.log10(2), rel=1e-3)


def test_overlay_is_in_image_pixels(two_decays, exact_figure) -> None:
    figure = exact_figure(T, {"c1": exact_a()})
    overlay = score_replication(ReplicationRequest(model_ir=two_decays, figure=figure)).curves[0].overlay_pixels
    assert overlay[0] == pytest.approx((10.0, 30.0), abs=0.5)  # t=0 is x=10px; A=80 is y=110-80.
    assert overlay[-1][0] == pytest.approx(110.0, abs=0.5)


def oscillator(frequency: float) -> ModelIR:
    return make_model({"P": "w Q", "Q": "-w P"}, {"P": 0.0, "Q": 1.0}, w=frequency)


def test_peak_time_error(exact_figure) -> None:
    figure = exact_figure(T, {"c1": np.sin(0.4 * T)}, labels={"c1": "P"})
    score = score_replication(ReplicationRequest(model_ir=oscillator(0.5), figure=figure)).curves[0]
    assert score.observed_peak_time == pytest.approx(np.pi / 0.8, abs=0.06)
    assert score.simulated_peak_time == pytest.approx(np.pi, abs=0.03)
    assert score.peak_time_error == pytest.approx(np.pi / 0.8 - np.pi, abs=0.08)


def test_equal_peaks_of_an_oscillation_are_paired_with_their_neighbour(exact_figure) -> None:
    second_peak_highest = np.sin(2 * T) + np.where(T > 3, 0.001, 0.0) * (T < 5)
    figure = exact_figure(T, {"c1": second_peak_highest}, labels={"c1": "P"})
    score = score_replication(ReplicationRequest(model_ir=oscillator(2.0), figure=figure)).curves[0]
    assert score.observed_peak_time == pytest.approx(5 * np.pi / 4, abs=0.1)
    assert score.peak_time_error < 0.1


def test_monotone_curve_has_no_peak_time(two_decays, exact_figure) -> None:
    figure = exact_figure(T, {"c1": exact_a()})
    assert score_replication(ReplicationRequest(model_ir=two_decays, figure=figure)).curves[0].peak_time_error is None


# --- Matching curves to variables ---


@pytest.mark.parametrize("label", ["A", "a level", "A(t)", "A Level"])
def test_legend_label_beats_a_closer_looking_curve(exact_figure, label: str) -> None:
    """Here A is badly wrong and B happens to look like the published A."""
    model = make_model({"A": "-a A", "B": "-b B"}, {"A": 80.0, "B": 80.0}, a=5.0, b=0.5)
    figure = exact_figure(T, {"c1": exact_a()}, labels={"c1": label})
    report = score_replication(ReplicationRequest(model_ir=model, figure=figure))
    assert report.curves[0].variable == "A"
    assert report.status == "divergent"


def test_requested_assignment_overrides_the_legend(two_decays, exact_figure) -> None:
    figure = exact_figure(T, {"c1": exact_a()}, labels={"c1": "A"})
    request = ReplicationRequest(model_ir=two_decays, figure=figure, curve_assignment={"c1": "B"})
    assert score_replication(request).curves[0].variable == "B"


def test_surplus_curves_are_reported_not_scored(two_decays, exact_figure) -> None:
    figure = exact_figure(T, {"c1": exact_a(), "raw": 10 * T, "c2": exact_b()})
    report = score_replication(ReplicationRequest(model_ir=two_decays, figure=figure))
    assert {score.curve_id for score in report.curves} == {"c1", "c2"}
    assert "raw" in report.warnings[0]


@pytest.mark.parametrize(
    "bad_input",
    [
        {"curve_assignment": {"nope": "A"}},
        {"curve_assignment": {"c1": "nope"}},
        {"curve_assignment": {"c1": "A", "c2": "A"}},
        {"parameter_overrides": {"nope": 1.0}},
        {"parameter_overrides": {"A": 1.0}},
        {"initial_overrides": {"a": 1.0}},
    ],
)
def test_unknown_or_conflicting_symbols_are_rejected(two_decays, exact_figure, bad_input) -> None:
    figure = exact_figure(T, {"c1": exact_a(), "c2": exact_b()})
    with pytest.raises(ReplicationError):
        score_replication(ReplicationRequest(model_ir=two_decays, figure=figure, **bad_input))


def test_figures_without_usable_curves_are_rejected(two_decays, exact_figure) -> None:
    too_short = exact_figure(T[:2], {"c1": exact_a()[:2]})
    with pytest.raises(ReplicationError, match="no usable curves"):
        score_replication(ReplicationRequest(model_ir=two_decays, figure=too_short))
    uneven = exact_figure(T, {"c1": exact_a()[:-1]})
    with pytest.raises(ReplicationError, match="x values"):
        score_replication(ReplicationRequest(model_ir=two_decays, figure=uneven))


@pytest.mark.parametrize("benchmark_id", ["seir_epidemic", "pk_two_compartment", "lotka_volterra_oscillator"])
def test_clean_benchmarks_replicate_from_their_pdf_figure(benchmark_figure, benchmark_id: str) -> None:
    report = score_replication(
        ReplicationRequest(model_ir=get_benchmark_model(benchmark_id), figure=benchmark_figure(benchmark_id))
    )
    assert report.status == "verified"
    assert report.r_squared > 0.99
