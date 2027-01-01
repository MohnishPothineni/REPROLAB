"""Tests for symbolic validation, Jacobian accuracy, conservation laws, unit checks, and SciPy compilation."""

from __future__ import annotations

import numpy as np
import pytest

from reprolab.benchmarks import get_benchmark_model
from reprolab.math_compiler import (
    ModelCompilationError,
    compile_ode_system,
    validate_model_ir,
)
from reprolab.schemas import (
    EquationSpec,
    ModelIR,
    PaperMetadata,
    ParameterSpec,
    StateVariable,
)


def test_seir_conservation_law_and_jacobian() -> None:
    ir = get_benchmark_model("seir_epidemic")
    compiled = compile_ode_system(ir)
    assert compiled.validation.is_valid
    assert compiled.validation.is_simulatable
    assert len(compiled.validation.conservation_laws) == 1
    law = compiled.validation.conservation_laws[0]
    assert set(law.variables) == {"S", "E", "I", "R"}
    assert law.initial_total == pytest.approx(1000.0)

    # Verify analytical Jacobian against central finite differences
    y0 = np.array([990.0, 5.0, 5.0, 0.0])
    j_analytic = compiled.jacobian(0.0, y0)
    eps = 1e-6
    j_fd = np.zeros_like(j_analytic)
    for col in range(len(y0)):
        dy = np.zeros_like(y0)
        dy[col] = eps
        f_plus = compiled.rhs(0.0, y0 + dy)
        f_minus = compiled.rhs(0.0, y0 - dy)
        j_fd[:, col] = (f_plus - f_minus) / (2.0 * eps)
    np.testing.assert_allclose(j_analytic, j_fd, rtol=1e-5, atol=1e-7)

    # Simulation conservation drift must be near machine tolerance
    sim = compiled.simulate_preview(num_points=200)
    assert sim.success
    assert sim.conservation_drift[law.expression] < 1e-6


def test_biomodels_unit_mismatch_and_missing_ic() -> None:
    ir = get_benchmark_model("biomodels_unit_mismatch")
    report, _ = validate_model_ir(ir)
    assert report.is_valid
    assert report.is_simulatable
    unit_issues = [i for i in report.issues if i.code == "UNIT_MISMATCH"]
    assert len(unit_issues) == 1
    assert unit_issues[0].symbol == "k_deg"
    assert "24x" in (unit_issues[0].suggestion or "")

    ir_missing = get_benchmark_model("biomodels_unit_mismatch", missing_ic=True)
    report_missing, _ = validate_model_ir(ir_missing)
    assert report_missing.is_valid
    assert not report_missing.is_simulatable
    assert "Y" in report_missing.missing_initial_conditions
    with pytest.raises(ModelCompilationError):
        compile_ode_system(ir_missing)


def test_missing_parameter_flagged() -> None:
    ir = get_benchmark_model("seir_epidemic")
    ir.parameters[0].value = None
    ir.parameters[0].value_missing = True
    report, _ = validate_model_ir(ir)
    assert report.is_valid
    assert not report.is_simulatable
    assert report.missing_parameters == ["beta"]


def test_zero_denominator_at_initial_condition() -> None:
    ir = ModelIR(
        paper=PaperMetadata(title="Singularity test"),
        time_span=(0.0, 10.0),
        state_variables=[StateVariable(symbol="x", name="X", initial_value=0.0)],
        parameters=[ParameterSpec(symbol="k", name="Rate", value=1.0)],
        equations=[EquationSpec(target_variable="x", rhs_latex=r"\frac{k}{x}")],
    )
    report, _ = validate_model_ir(ir)
    assert not report.is_valid
    assert any(i.code == "ZERO_DENOMINATOR_AT_IC" for i in report.issues)


def test_undeclared_symbol_and_missing_equation() -> None:
    ir = ModelIR(
        paper=PaperMetadata(title="Incomplete model"),
        time_span=(0.0, 10.0),
        state_variables=[
            StateVariable(symbol="x", name="X", initial_value=1.0),
            StateVariable(symbol="y", name="Y", initial_value=0.0),
        ],
        parameters=[],
        equations=[EquationSpec(target_variable="x", rhs_latex="-mystery * x")],
    )
    report, _ = validate_model_ir(ir)
    assert not report.is_valid
    codes = {i.code for i in report.issues}
    assert "UNDECLARED_SYMBOL" in codes
    assert "MISSING_EQUATION" in codes


def test_stiff_system_recommends_radau() -> None:
    ir = ModelIR(
        paper=PaperMetadata(title="Stiff decay"),
        time_span=(0.0, 10.0),
        state_variables=[
            StateVariable(symbol="u", name="Fast", initial_value=1.0),
            StateVariable(symbol="v", name="Slow", initial_value=1.0),
        ],
        parameters=[
            ParameterSpec(symbol="k1", name="Fast rate", value=1000.0),
            ParameterSpec(symbol="k2", name="Slow rate", value=0.5),
        ],
        equations=[
            EquationSpec(target_variable="u", rhs_latex="-k1 * u"),
            EquationSpec(target_variable="v", rhs_latex="-k2 * v"),
        ],
    )
    compiled = compile_ode_system(ir)
    assert compiled.validation.recommended_solver == "Radau"
    sim = compiled.simulate_preview(num_points=100)
    assert sim.success
    assert sim.solver_used == "Radau"


def test_exponential_decay_with_lambda_matches_exact_solution() -> None:
    ir = ModelIR(
        paper=PaperMetadata(title="Analytical exponential decay"),
        time_unit="hours",
        time_span=(0.0, 10.0),
        state_variables=[StateVariable(symbol="y", name="Concentration", initial_value=50.0)],
        parameters=[ParameterSpec(symbol="lambda", name="Decay rate", value=0.35, unit="1/hours")],
        equations=[EquationSpec(target_variable="y", rhs_latex=r"-\lambda y")],
    )
    compiled = compile_ode_system(ir)
    sim = compiled.simulate_preview(num_points=101)
    assert sim.success
    t_arr = np.array(sim.t)
    expected = 50.0 * np.exp(-0.35 * t_arr)
    np.testing.assert_allclose(np.array(sim.series["y"]), expected, rtol=1e-5, atol=1e-5)

    # Also verify generated Python RHS source compiles cleanly despite 'lambda' parameter
    src = compiled.to_python_rhs_source(include_jacobian=True)
    assert "lambda_" in src
    assert "params['lambda']" in src
    ns: dict[str, object] = {"np": np}
    exec(compile(src, "<generated>", "exec"), ns)
    assert callable(ns["ode_rhs"])
    rhs_val = ns["ode_rhs"](0.0, [50.0], {"lambda": 0.35})
    assert rhs_val[0] == pytest.approx(-17.5)
