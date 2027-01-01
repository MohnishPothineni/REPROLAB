"""Tests for safe LaTeX/Unicode normalization, collision guards, and injection prevention."""

from __future__ import annotations

import pytest
import sympy as sp

from reprolab.math_compiler.latex_parser import (
    UnsafeExpressionError,
    build_safe_ident_map,
    parse_math_expression,
)


def test_nested_fractions_and_sqrt() -> None:
    expr = parse_math_expression(
        r"\frac{\alpha + \frac{\beta}{1 + \sqrt{x}}}{N}",
        ["alpha", "beta", "x", "N"],
    )
    alpha, beta, x, N = [sp.Symbol(s, real=True) for s in ("alpha", "beta", "x", "N")]
    assert sp.simplify(expr - (alpha + beta / (1 + sp.sqrt(x))) / N) == 0


def test_unicode_greek_and_operators() -> None:
    expr = parse_math_expression(
        "−β × S · I / N + γ − λ C",
        ["beta", "S", "I", "N", "gamma", "lambda", "C"],
    )
    assert {s.name for s in expr.free_symbols} == {"beta", "S", "I", "N", "gamma", "lambda", "C"}
    beta, S, I, N, gamma, lam, C = [
        sp.Symbol(s, real=True) for s in ("beta", "S", "I", "N", "gamma", "lambda", "C")
    ]
    assert sp.simplify(expr - (-beta * S * I / N + gamma - lam * C)) == 0


def test_subscripts_and_powers() -> None:
    expr = parse_math_expression(
        r"-k_{12} C_{central} + k_{21} C_{periph} + a^{2} - b^3 + \left(x + 1\right)\; y",
        ["k_12", "C_central", "k_21", "C_periph", "a", "b", "x", "y"],
    )
    assert {s.name for s in expr.free_symbols} == {"k_12", "C_central", "k_21", "C_periph", "a", "b", "x", "y"}
    a, b = sp.Symbol("a", real=True), sp.Symbol("b", real=True)
    assert expr.subs({s: 0 for s in expr.free_symbols if s not in (a, b)}) == a**2 - b**3


def test_implicit_multiplication_and_concatenated_symbols() -> None:
    expr = parse_math_expression(r"-\frac{\beta SI}{N} + 2(S + I)E", ["beta", "S", "I", "N", "E"])
    beta, S, I, N, E = [sp.Symbol(s, real=True) for s in ("beta", "S", "I", "N", "E")]
    assert sp.simplify(expr - (-beta * S * I / N + 2 * (S + I) * E)) == 0


def test_sympy_builtin_collision_guard() -> None:
    syms = ["S", "E", "I", "N", "C", "O", "Q", "beta", "gamma"]
    expr = parse_math_expression("S + E + I + N + C + O + Q + beta + gamma", syms)
    assert {s.name for s in expr.free_symbols} == set(syms)
    for sym_name in syms:
        assert sp.Symbol(sym_name, real=True) in expr.free_symbols
    assert expr.diff(sp.Symbol("I", real=True)) == 1
    assert expr.diff(sp.Symbol("E", real=True)) == 1
    assert expr.diff(sp.Symbol("gamma", real=True)) == 1


def test_python_reserved_keyword_lambda() -> None:
    expr = parse_math_expression(r"-\lambda y + k", ["lambda", "y", "k"])
    assert {s.name for s in expr.free_symbols} == {"lambda", "y", "k"}
    mapping = build_safe_ident_map(["lambda", "lambda_", "y"])
    assert mapping["lambda"] != mapping["lambda_"]
    assert mapping["lambda"].isidentifier()
    assert mapping["lambda"] != "lambda"


def test_allowed_math_functions_and_scientific_literals() -> None:
    expr = parse_math_expression(r"1.5e-3 * \exp(-0.25 * t) + \ln(1 + x) + \sin(t)", ["t", "x"])
    assert {s.name for s in expr.free_symbols} == {"t", "x"}


def test_state_variable_time_argument_notation_stripped() -> None:
    known = ["c2", "u", "y", "C_central", "k", "t"]
    states = ["u", "y", "C_central"]

    expr1 = parse_math_expression("-c2 * u(t) * y(t)", known, state_variables=states, time_variable="t")
    c2, u, y, C_central, k, t = [sp.Symbol(s, real=True) for s in known]
    assert sp.simplify(expr1 - (-c2 * u * y)) == 0
    assert t not in expr1.free_symbols

    expr2 = parse_math_expression(r"u\left(t\right) y\left(t\right) + C_{central}(t)", known, state_variables=states, time_variable="t")
    assert sp.simplify(expr2 - (u * y + C_central)) == 0
    assert t not in expr2.free_symbols

    # Preserve exp(t), explicit multiplication u * (t), and non-state calls like k(t + 1) -> k*(t+1)
    expr3 = parse_math_expression(r"\exp(t) + u * (t) + k * (t + 1)", known, state_variables=states, time_variable="t")
    assert sp.simplify(expr3 - (sp.exp(t) + u * t + k * (t + 1))) == 0
    expr4 = parse_math_expression("k(t + 1)", known, state_variables=states, time_variable="t")
    assert sp.simplify(expr4 - k * (t + 1)) == 0


@pytest.mark.parametrize(
    "payload",
    [
        "__import__('os').system('echo hi')",
        "os.system('ls')",
        "eval('1+1')",
        "exec('x=1')",
        "open('/etc/passwd')",
        "x.__class__",
        "a.b + 1",
        "x; y",
        "x = 1",
        "x[0] + 1",
        "globals()",
        r"\mathrm{import}(x)",
    ],
)
def test_injection_payloads_rejected(payload: str) -> None:
    with pytest.raises(UnsafeExpressionError):
        parse_math_expression(payload, ["x", "y", "a", "b"])
