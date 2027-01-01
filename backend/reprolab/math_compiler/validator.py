"""Symbolic validation, unit mismatch checking, conservation laws, and stiffness hints."""

from __future__ import annotations

import itertools
import math
import re

import numpy as np
import sympy as sp

from reprolab.math_compiler.latex_parser import UnsafeExpressionError, parse_math_expression
from reprolab.schemas.model_ir import (
    ConservationLaw,
    ModelIR,
    SolverType,
    ValidationIssue,
    ValidationReport,
)

# Canonical conversion to seconds for common time units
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


def _extract_canonical_time_unit(unit_str: str | None) -> tuple[str, float] | None:
    """Extract (canonical_unit_name, seconds_per_unit) from strings like 'days', 'hour^-1', '1/hr'."""
    if not unit_str:
        return None
    s = unit_str.strip().lower()
    # Match inverse rate patterns first: '1/hour', '/hr', 'hours^-1', 'hr**-1', 'per day'
    inv_patterns = [
        r"(?:^|\b)1\s*/\s*([a-z]+)\b",
        r"^\s*/\s*([a-z]+)\b",
        r"\b([a-z]+)\s*(?:\^|\*\*)\s*\(?\s*-1\s*\)?",
        r"\bper\s+([a-z]+)\b",
        r"/\s*([a-z]+)\b",
    ]
    for pat in inv_patterns:
        match = re.search(pat, s)
        if match:
            tok = match.group(1)
            if tok in _TIME_UNIT_TO_SECONDS:
                return _normalize_unit_name(tok), _TIME_UNIT_TO_SECONDS[tok]
    # Direct unit string (for model_ir.time_unit)
    for tok in re.findall(r"[a-z]+", s):
        if tok in _TIME_UNIT_TO_SECONDS:
            return _normalize_unit_name(tok), _TIME_UNIT_TO_SECONDS[tok]
    return None


def _normalize_unit_name(tok: str) -> str:
    sec = _TIME_UNIT_TO_SECONDS[tok]
    for canonical, val in (
        ("seconds", 1.0),
        ("minutes", 60.0),
        ("hours", 3600.0),
        ("days", 86400.0),
        ("weeks", 604800.0),
        ("years", 31536000.0),
    ):
        if math.isclose(sec, val):
            return canonical
    return tok


def _format_scale_factor(param_sec: float, model_sec: float) -> str:
    ratio = model_sec / param_sec
    if ratio >= 1:
        if math.isclose(ratio, round(ratio), rel_tol=1e-6):
            return f"{int(round(ratio))}x"
        return f"{ratio:.4g}x"
    inv = 1.0 / ratio
    if math.isclose(inv, round(inv), rel_tol=1e-6):
        return f"1/{int(round(inv))}x"
    return f"{ratio:.4g}x"


def _detect_conservation_laws(
    state_order: list[str],
    parsed_eqs: dict[str, sp.Expr],
    ic_map: dict[str, float | None],
) -> list[ConservationLaw]:
    laws: list[ConservationLaw] = []
    if not state_order or any(v not in parsed_eqs for v in state_order):
        return laws

    # First check full-system conservation sum(f_i) == 0.
    total_expr = sum((parsed_eqs[v] for v in state_order), sp.Integer(0))
    if sp.simplify(total_expr) == 0:
        ics = [ic_map.get(v) for v in state_order]
        init_total = float(sum(x for x in ics if x is not None)) if all(x is not None for x in ics) else None
        laws.append(
            ConservationLaw(
                expression=" + ".join(state_order),
                variables=list(state_order),
                initial_total=init_total,
            )
        )
        return laws

    # If full sum is nonzero and system is small, search proper subsets of size >= 2.
    if len(state_order) <= 6:
        for size in range(len(state_order) - 1, 1, -1):
            for combo in itertools.combinations(state_order, size):
                subset_expr = sum((parsed_eqs[v] for v in combo), sp.Integer(0))
                if sp.simplify(subset_expr) == 0:
                    ics = [ic_map.get(v) for v in combo]
                    init_total = (
                        float(sum(x for x in ics if x is not None)) if all(x is not None for x in ics) else None
                    )
                    laws.append(
                        ConservationLaw(
                            expression=" + ".join(combo),
                            variables=list(combo),
                            initial_total=init_total,
                        )
                    )
                    return laws
    return laws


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
        mags = np.abs(eigvals)
        reals = np.abs(np.real(eigvals))
        nonzero_reals = reals[reals > 1e-12]
        if len(nonzero_reals) >= 2:
            stiffness_ratio = float(nonzero_reals.max() / nonzero_reals.min())
            if stiffness_ratio > 100.0:
                return "Radau"
        t_horizon = time_span[1] - time_span[0]
        if mags.size > 0 and float(mags.max()) * t_horizon > 1000.0:
            return "Radau"
    except Exception:
        return "RK45"
    return "RK45"


def validate_model_ir(model_ir: ModelIR) -> tuple[ValidationReport, dict[str, sp.Expr]]:
    """Validate a ModelIR symbolically and return (ValidationReport, parsed_equations_by_var)."""
    issues: list[ValidationIssue] = []
    parsed_eqs: dict[str, sp.Expr] = {}
    canonical_equations: dict[str, str] = {}
    canonical_latex: dict[str, str] = {}

    if not model_ir.state_variables:
        issues.append(
            ValidationIssue(
                severity="error",
                code="NO_STATE_VARIABLES",
                message="Model defines no state variables.",
            )
        )
    if not model_ir.equations:
        issues.append(
            ValidationIssue(
                severity="error",
                code="NO_EQUATIONS",
                message="Model defines no ODE equations.",
            )
        )

    # Uniqueness checks
    state_symbols = [sv.symbol for sv in model_ir.state_variables]
    param_symbols = [p.symbol for p in model_ir.parameters]
    seen_states: set[str] = set()
    for sym in state_symbols:
        if sym in seen_states:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="DUPLICATE_STATE_VARIABLE",
                    message=f"Duplicate state variable symbol '{sym}'.",
                    symbol=sym,
                )
            )
        seen_states.add(sym)

    seen_params: set[str] = set()
    for sym in param_symbols:
        if sym in seen_params:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="DUPLICATE_PARAMETER",
                    message=f"Duplicate parameter symbol '{sym}'.",
                    symbol=sym,
                )
            )
        seen_params.add(sym)

    overlap = seen_states & seen_params
    for sym in sorted(overlap):
        issues.append(
            ValidationIssue(
                severity="error",
                code="SYMBOL_COLLISION",
                message=f"Symbol '{sym}' is declared as both a state variable and a parameter.",
                symbol=sym,
            )
        )

    state_order = list(dict.fromkeys(state_symbols))
    declared_symbols = set(state_order) | set(param_symbols) | {model_ir.time_variable}
    known_list = list(dict.fromkeys(state_order + param_symbols + [model_ir.time_variable]))

    # Missing ICs and missing parameters
    missing_ics: list[str] = []
    ic_map: dict[str, float | None] = {}
    for sv in model_ir.state_variables:
        ic_map[sv.symbol] = sv.initial_value
        if sv.initial_value is None or sv.initial_value_missing:
            missing_ics.append(sv.symbol)
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="MISSING_INITIAL_CONDITION",
                    message=f"Initial condition for '{sv.symbol}' is missing.",
                    symbol=sv.symbol,
                    suggestion="Provide an initial value or fit it via inverse optimization.",
                )
            )

    missing_params: list[str] = []
    param_map: dict[str, float | None] = {}
    for p in model_ir.parameters:
        param_map[p.symbol] = p.value
        if p.value is None or p.value_missing:
            missing_params.append(p.symbol)
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="MISSING_PARAMETER",
                    message=f"Numeric value for parameter '{p.symbol}' is missing.",
                    symbol=p.symbol,
                    suggestion="Provide a value or fit it via inverse optimization.",
                )
            )

    # Parse every equation safely
    seen_targets: set[str] = set()
    for eq in model_ir.equations:
        target = eq.target_variable
        if target in seen_targets:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="DUPLICATE_EQUATION",
                    message=f"Multiple ODE equations target '{target}'.",
                    symbol=target,
                )
            )
            continue
        seen_targets.add(target)

        if target not in seen_states:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="UNDECLARED_TARGET",
                    message=f"Equation targets undeclared state variable '{target}'.",
                    symbol=target,
                )
            )

        raw_expr = eq.rhs_latex or eq.rhs_sympy or ""
        try:
            expr = parse_math_expression(raw_expr, known_list)
        except UnsafeExpressionError as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="UNSAFE_EXPRESSION",
                    message=f"Unsafe expression in d{target}/dt: {exc}",
                    symbol=target,
                )
            )
            continue
        except ValueError as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="PARSE_ERROR",
                    message=f"Could not parse d{target}/dt: {exc}",
                    symbol=target,
                )
            )
            continue

        parsed_eqs[target] = expr
        canonical_equations[target] = str(expr)
        canonical_latex[target] = sp.latex(expr)

        # Undeclared symbols check
        free_names = {sym.name for sym in expr.free_symbols}
        for fname in sorted(free_names - declared_symbols):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="UNDECLARED_SYMBOL",
                    message=f"Symbol '{fname}' in d{target}/dt is not declared as a state variable, parameter, or time variable.",
                    symbol=fname,
                )
            )

    # Missing equations for declared state variables
    for sv_sym in state_order:
        if sv_sym not in seen_targets:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="MISSING_EQUATION",
                    message=f"State variable '{sv_sym}' has no defining ODE equation.",
                    symbol=sv_sym,
                )
            )

    # Time-unit mismatch check between model_ir.time_unit and parameter units
    model_time_info = _extract_canonical_time_unit(model_ir.time_unit)
    if model_time_info is not None:
        model_unit_name, model_sec = model_time_info
        for p in model_ir.parameters:
            if not p.unit:
                continue
            # Check only rate-like units containing inverse time (1/x, /x, x^-1, per x)
            unit_lower = p.unit.lower()
            has_inv_time = bool(
                re.search(r"(?:/|per\s+|\^|\*\*)", unit_lower)
            )
            if not has_inv_time:
                continue
            p_time_info = _extract_canonical_time_unit(p.unit)
            if p_time_info is None:
                continue
            p_unit_name, p_sec = p_time_info
            if not math.isclose(p_sec, model_sec, rel_tol=1e-6):
                scale = _format_scale_factor(p_sec, model_sec)
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="UNIT_MISMATCH",
                        message=(
                            f"Parameter '{p.symbol}' has unit '{p.unit}' ({p_unit_name}), "
                            f"which disagrees with model time unit '{model_unit_name}'."
                        ),
                        symbol=p.symbol,
                        suggestion=(
                            f"Convert '{p.symbol}' to per-{model_unit_name} units "
                            f"(multiply by {scale})."
                        ),
                    )
                )

    # Build symbolic substitution map when values exist
    sym_map: dict[sp.Symbol, float] = {
        sp.Symbol(model_ir.time_variable, real=True): float(model_ir.time_span[0])
    }
    all_numeric = len(missing_ics) == 0 and len(missing_params) == 0
    if all_numeric:
        for sv in model_ir.state_variables:
            assert sv.initial_value is not None
            sym_map[sp.Symbol(sv.symbol, real=True)] = float(sv.initial_value)
        for p in model_ir.parameters:
            assert p.value is not None
            sym_map[sp.Symbol(p.symbol, real=True)] = float(p.value)

    # Denominator / singularity check at Initial Conditions
    if all_numeric and parsed_eqs:
        for target, expr in parsed_eqs.items():
            try:
                _num, den = sp.fraction(sp.together(expr))
                if den != 1:
                    den_val = den.subs(sym_map).evalf()
                    if den_val.is_number:
                        val_complex = complex(den_val)
                        if abs(val_complex) < 1e-12:
                            issues.append(
                                ValidationIssue(
                                    severity="error",
                                    code="ZERO_DENOMINATOR_AT_IC",
                                    message=(
                                        f"Equation d{target}/dt has denominator '{den}' "
                                        f"evaluating to 0 at initial conditions."
                                    ),
                                    symbol=target,
                                    suggestion="Adjust initial conditions or parameter values to avoid division by zero.",
                                )
                            )
            except Exception:
                # Non-fatal if symbolic denominator evaluation fails
                pass

    # Conservation laws
    conservation_laws = _detect_conservation_laws(state_order, parsed_eqs, ic_map)

    # Symbolic Jacobian & stiffness hint
    jacobian_symbolic: list[list[str]] = []
    recommended_solver: SolverType = "RK45"
    has_blocking_error = any(issue.severity == "error" for issue in issues)
    if state_order and all(v in parsed_eqs for v in state_order) and not has_blocking_error:
        rhs_vec = sp.Matrix([parsed_eqs[v] for v in state_order])
        state_syms = [sp.Symbol(v, real=True) for v in state_order]
        j_mat = rhs_vec.jacobian(state_syms)
        jacobian_symbolic = [[str(j_mat[i, k]) for k in range(j_mat.cols)] for i in range(j_mat.rows)]
        if all_numeric:
            recommended_solver = _recommend_solver(j_mat, sym_map, model_ir.time_span)

    is_valid = not has_blocking_error
    is_simulatable = is_valid and len(missing_ics) == 0 and len(missing_params) == 0

    report = ValidationReport(
        is_valid=is_valid,
        is_simulatable=is_simulatable,
        canonical_equations=canonical_equations,
        canonical_latex=canonical_latex,
        jacobian_symbolic=jacobian_symbolic,
        conservation_laws=conservation_laws,
        missing_parameters=missing_params,
        missing_initial_conditions=missing_ics,
        recommended_solver=recommended_solver,
        issues=issues,
    )
    return report, parsed_eqs
