"""Symbolic validation, unit mismatch checking, conservation laws, and stiffness hints."""

from __future__ import annotations

import itertools
import math
import re

import numpy as np
import sympy as sp

from reprolab.math_compiler.latex_parser import UnsafeExpressionError, parse_math_expression
from reprolab.schemas import ConservationLaw, ModelIR, SolverType, ValidationIssue, ValidationReport

_TIME_UNIT_TO_SECONDS: dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
    "wk": 604800.0,
    "week": 604800.0,
    "weeks": 604800.0,
    "yr": 31536000.0,
    "year": 31536000.0,
    "years": 31536000.0,
}

_CANONICAL_UNITS = (
    ("seconds", 1.0),
    ("minutes", 60.0),
    ("hours", 3600.0),
    ("days", 86400.0),
    ("weeks", 604800.0),
    ("years", 31536000.0),
)

_INV_TIME_PATTERNS = (
    re.compile(r"(?:^|\b)1\s*/\s*([a-z]+)\b"),
    re.compile(r"^\s*/\s*([a-z]+)\b"),
    re.compile(r"\b([a-z]+)\s*(?:\^|\*\*)\s*\(?\s*-1\s*\)?"),
    re.compile(r"\bper\s+([a-z]+)\b"),
    re.compile(r"/\s*([a-z]+)\b"),
)


def extract_canonical_time_unit(unit_str: str | None) -> tuple[str, float] | None:
    """Extract (canonical_unit_name, seconds_per_unit) from strings like 'days', 'hour^-1', '1/hr'."""
    if not unit_str:
        return None
    s = unit_str.strip().lower()
    for pat in _INV_TIME_PATTERNS:
        if (m := pat.search(s)) and m.group(1) in _TIME_UNIT_TO_SECONDS:
            sec = _TIME_UNIT_TO_SECONDS[m.group(1)]
            name = next((c for c, v in _CANONICAL_UNITS if math.isclose(sec, v)), m.group(1))
            return name, sec
    for tok in re.findall(r"[a-z]+", s):
        if tok in _TIME_UNIT_TO_SECONDS:
            sec = _TIME_UNIT_TO_SECONDS[tok]
            name = next((c for c, v in _CANONICAL_UNITS if math.isclose(sec, v)), tok)
            return name, sec
    return None


def _format_scale_factor(param_sec: float, model_sec: float) -> str:
    ratio = model_sec / param_sec
    if ratio >= 1:
        return f"{int(round(ratio))}x" if math.isclose(ratio, round(ratio), rel_tol=1e-6) else f"{ratio:.4g}x"
    inv = 1.0 / ratio
    return f"1/{int(round(inv))}x" if math.isclose(inv, round(inv), rel_tol=1e-6) else f"{ratio:.4g}x"


def _detect_conservation_laws(
    state_order: list[str],
    parsed_eqs: dict[str, sp.Expr],
    ic_map: dict[str, float | None],
) -> list[ConservationLaw]:
    if not state_order or any(v not in parsed_eqs for v in state_order):
        return []
    subsets = (
        (combo for size in range(len(state_order) - 1, 1, -1) for combo in itertools.combinations(state_order, size))
        if len(state_order) <= 6
        else ()
    )
    for combo in itertools.chain([tuple(state_order)], subsets):
        if sp.simplify(sum((parsed_eqs[v] for v in combo), sp.Integer(0))) == 0:
            ics = [ic_map.get(v) for v in combo]
            init_total = float(sum(x for x in ics if x is not None)) if all(x is not None for x in ics) else None
            return [ConservationLaw(expression=" + ".join(combo), variables=list(combo), initial_total=init_total)]
    return []


def _recommend_solver(
    jacobian_expr: sp.Matrix,
    subs_map: dict[sp.Symbol, float],
    time_span: tuple[float, float],
) -> SolverType:
    if jacobian_expr.rows == 0:
        return "RK45"
    try:
        j_num = np.array(jacobian_expr.subs(subs_map).evalf().tolist(), dtype=float)
        if not np.all(np.isfinite(j_num)):
            return "Radau"
        eigvals = np.linalg.eigvals(j_num)
        nonzero_reals = np.abs(np.real(eigvals))[np.abs(np.real(eigvals)) > 1e-12]
        if len(nonzero_reals) >= 2 and float(nonzero_reals.max() / nonzero_reals.min()) > 100.0:
            return "Radau"
        if eigvals.size > 0 and float(np.abs(eigvals).max()) * (time_span[1] - time_span[0]) > 1000.0:
            return "Radau"
    except Exception:
        return "RK45"
    return "RK45"


def validate_model_ir(model_ir: ModelIR) -> tuple[ValidationReport, dict[str, sp.Expr], sp.Matrix | None]:
    """Validate a ModelIR symbolically and return (ValidationReport, parsed_eqs, symbolic_jacobian)."""
    issues: list[ValidationIssue] = []
    parsed_eqs: dict[str, sp.Expr] = {}
    canonical_equations: dict[str, str] = {}
    canonical_latex: dict[str, str] = {}

    if not model_ir.state_variables:
        issues.append(ValidationIssue(severity="error", code="NO_STATE_VARIABLES", message="Model defines no state variables."))
    if not model_ir.equations:
        issues.append(ValidationIssue(severity="error", code="NO_EQUATIONS", message="Model defines no ODE equations."))

    state_symbols = [sv.symbol for sv in model_ir.state_variables]
    param_symbols = [p.symbol for p in model_ir.parameters]
    seen_states: set[str] = set()
    for sym in state_symbols:
        if sym in seen_states:
            issues.append(ValidationIssue(severity="error", code="DUPLICATE_STATE_VARIABLE", message=f"Duplicate state variable symbol '{sym}'.", symbol=sym))
        seen_states.add(sym)

    seen_params: set[str] = set()
    for sym in param_symbols:
        if sym in seen_params:
            issues.append(ValidationIssue(severity="error", code="DUPLICATE_PARAMETER", message=f"Duplicate parameter symbol '{sym}'.", symbol=sym))
        seen_params.add(sym)

    for sym in sorted(seen_states & seen_params):
        issues.append(ValidationIssue(severity="error", code="SYMBOL_COLLISION", message=f"Symbol '{sym}' is declared as both a state variable and a parameter.", symbol=sym))

    state_order = list(dict.fromkeys(state_symbols))
    declared_symbols = set(state_order) | set(param_symbols) | {model_ir.time_variable}
    known_list = list(dict.fromkeys(state_order + param_symbols + [model_ir.time_variable]))

    ic_map = {sv.symbol: sv.initial_value for sv in model_ir.state_variables}
    missing_ics = [sv.symbol for sv in model_ir.state_variables if sv.initial_value is None]
    for sym in missing_ics:
        issues.append(ValidationIssue(severity="warning", code="MISSING_INITIAL_CONDITION", message=f"Initial condition for '{sym}' is missing.", symbol=sym, suggestion="Provide an initial value or fit it via inverse optimization."))

    missing_params = [p.symbol for p in model_ir.parameters if p.value is None]
    for sym in missing_params:
        issues.append(ValidationIssue(severity="warning", code="MISSING_PARAMETER", message=f"Numeric value for parameter '{sym}' is missing.", symbol=sym, suggestion="Provide a value or fit it via inverse optimization."))

    seen_targets: set[str] = set()
    for eq in model_ir.equations:
        target = eq.target_variable
        if target in seen_targets:
            issues.append(ValidationIssue(severity="error", code="DUPLICATE_EQUATION", message=f"Multiple ODE equations target '{target}'.", symbol=target))
            continue
        seen_targets.add(target)
        if target not in seen_states:
            issues.append(ValidationIssue(severity="error", code="UNDECLARED_TARGET", message=f"Equation targets undeclared state variable '{target}'.", symbol=target))

        try:
            expr = parse_math_expression(
                eq.rhs_latex or eq.rhs_sympy or "",
                known_list,
                state_variables=state_order,
                time_variable=model_ir.time_variable,
            )
        except UnsafeExpressionError as exc:
            issues.append(ValidationIssue(severity="error", code="UNSAFE_EXPRESSION", message=f"Unsafe expression in d{target}/dt: {exc}", symbol=target))
            continue
        except ValueError as exc:
            issues.append(ValidationIssue(severity="error", code="PARSE_ERROR", message=f"Could not parse d{target}/dt: {exc}", symbol=target))
            continue

        parsed_eqs[target] = expr
        canonical_equations[target] = str(expr)
        canonical_latex[target] = sp.latex(expr)
        for fname in sorted({sym.name for sym in expr.free_symbols} - declared_symbols):
            issues.append(ValidationIssue(severity="error", code="UNDECLARED_SYMBOL", message=f"Symbol '{fname}' in d{target}/dt is not declared as a state variable, parameter, or time variable.", symbol=fname))

    for sv_sym in state_order:
        if sv_sym not in seen_targets:
            issues.append(ValidationIssue(severity="error", code="MISSING_EQUATION", message=f"State variable '{sv_sym}' has no defining ODE equation.", symbol=sv_sym))

    model_time_info = extract_canonical_time_unit(model_ir.time_unit)
    if model_time_info is not None:
        model_unit_name, model_sec = model_time_info
        for p in model_ir.parameters:
            if not p.unit or not re.search(r"(?:/|per\s+|\^|\*\*)", p.unit.lower()):
                continue
            p_time_info = extract_canonical_time_unit(p.unit)
            if p_time_info is not None and not math.isclose(p_time_info[1], model_sec, rel_tol=1e-6):
                scale = _format_scale_factor(p_time_info[1], model_sec)
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="UNIT_MISMATCH",
                        message=f"Parameter '{p.symbol}' has unit '{p.unit}' ({p_time_info[0]}), which disagrees with model time unit '{model_unit_name}'.",
                        symbol=p.symbol,
                        suggestion=f"Convert '{p.symbol}' to per-{model_unit_name} units (multiply by {scale}).",
                    )
                )

    all_numeric = not missing_ics and not missing_params
    sym_map: dict[sp.Symbol, float] = {sp.Symbol(model_ir.time_variable, real=True): float(model_ir.time_span[0])}
    if all_numeric:
        for sv in model_ir.state_variables:
            sym_map[sp.Symbol(sv.symbol, real=True)] = float(sv.initial_value)  # type: ignore[arg-type]
        for p in model_ir.parameters:
            sym_map[sp.Symbol(p.symbol, real=True)] = float(p.value)  # type: ignore[arg-type]

        for target, expr in parsed_eqs.items():
            try:
                _num, den = sp.fraction(sp.together(expr))
                if den != 1:
                    den_val = den.subs(sym_map).evalf()
                    if den_val.is_number and abs(complex(den_val)) < 1e-12:
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                code="ZERO_DENOMINATOR_AT_IC",
                                message=f"Equation d{target}/dt has denominator '{den}' evaluating to 0 at initial conditions.",
                                symbol=target,
                                suggestion="Adjust initial conditions or parameter values to avoid division by zero.",
                            )
                        )
            except Exception:
                pass

    conservation_laws = _detect_conservation_laws(state_order, parsed_eqs, ic_map)

    j_mat: sp.Matrix | None = None
    jacobian_symbolic: list[list[str]] = []
    recommended_solver: SolverType = "RK45"
    has_blocking_error = any(issue.severity == "error" for issue in issues)
    if state_order and all(v in parsed_eqs for v in state_order) and not has_blocking_error:
        rhs_vec = sp.Matrix([parsed_eqs[v] for v in state_order])
        j_mat = rhs_vec.jacobian([sp.Symbol(v, real=True) for v in state_order])
        jacobian_symbolic = [[str(j_mat[i, k]) for k in range(j_mat.cols)] for i in range(j_mat.rows)]
        if all_numeric:
            recommended_solver = _recommend_solver(j_mat, sym_map, model_ir.time_span)

    report = ValidationReport(
        is_valid=not has_blocking_error,
        is_simulatable=not has_blocking_error and all_numeric,
        canonical_equations=canonical_equations,
        canonical_latex=canonical_latex,
        jacobian_symbolic=jacobian_symbolic,
        conservation_laws=conservation_laws,
        missing_parameters=missing_params,
        missing_initial_conditions=missing_ics,
        recommended_solver=recommended_solver,
        issues=issues,
    )
    return report, parsed_eqs, j_mat
