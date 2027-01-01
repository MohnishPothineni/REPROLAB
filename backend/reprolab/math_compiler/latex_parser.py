"""Deterministic LaTeX/Unicode normalizer and safe SymPy parser (no eval / no code execution)."""

from __future__ import annotations

import keyword
import re
from typing import Iterable

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations


class UnsafeExpressionError(ValueError):
    """Raised when an expression contains disallowed syntax or injection patterns."""


ALLOWED_FUNCTIONS: dict[str, object] = {
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "Max": sp.Max,
    "max": sp.Max,
    "Min": sp.Min,
    "min": sp.Min,
    "Piecewise": sp.Piecewise,
}

_ALLOWED_SYMPY_FUNCS: tuple[type, ...] = (
    sp.exp,
    sp.log,
    sp.sin,
    sp.cos,
    sp.tan,
    sp.Abs,
    sp.Max,
    sp.Min,
    sp.Piecewise,
)

ALLOWED_CONSTANTS: dict[str, sp.Expr] = {"pi": sp.pi}

_FORBIDDEN_KEYWORDS = {
    "import",
    "exec",
    "eval",
    "open",
    "os",
    "sys",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "compile",
    "builtins",
    "subprocess",
    "input",
    "breakpoint",
    "class",
    "def",
    "try",
    "except",
    "finally",
    "raise",
    "with",
    "yield",
    "async",
    "await",
    "while",
    "for",
    "return",
    "del",
    "execfile",
}

GREEK_UNICODE_MAP: dict[str, str] = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ϵ": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "ϑ": "theta",
    "κ": "kappa",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ξ": "xi",
    "ρ": "rho",
    "σ": "sigma",
    "τ": "tau",
    "φ": "phi",
    "ϕ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
    "Γ": "Gamma",
    "Δ": "Delta",
    "Λ": "Lambda",
    "Σ": "Sigma",
    "Ω": "Omega",
}

_LATEX_TOKEN_MAP: dict[str, str] = {
    "exp": "exp",
    "ln": "ln",
    "log": "log",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "pi": "pi",
    "max": "max",
    "min": "min",
    "cdot": "*",
    "times": "*",
    "div": "/",
    "varepsilon": "epsilon",
    "vartheta": "theta",
    "varphi": "phi",
    **{name: name for name in GREEK_UNICODE_MAP.values()},
}

_LATEX_TOKEN_RE = re.compile(
    r"\\(" + "|".join(sorted(_LATEX_TOKEN_MAP, key=len, reverse=True)) + r")(?![A-Za-z])"
)
_LATEX_WRAPPER_RE = re.compile(r"\\(?:mathrm|text(?:it|bf)?|math(?:it|bf|sf)|operatorname)\s*")
_FRAC_RE = re.compile(r"\\[dt]?frac\s*")
_SQRT_RE = re.compile(r"\\sqrt\s*")

_TOKEN_RE = re.compile(
    r"(?P<NUMBER>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<OP>\*\*|[+\-*/(),])"
    r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<WS>\s+)"
    r"|(?P<OTHER>.)"
)

_UNICODE_OPS_MAP = str.maketrans("−–—×·∗⋅÷₀₁₂₃₄₅₆₇₈₉", "---****/0123456789")
_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def to_safe_py_ident(name: str, taken: set[str] | None = None) -> str:
    """Convert a math symbol (e.g. 'lambda') into a valid, collision-free Python identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"v_{cleaned}"
    candidate = f"{cleaned}_" if keyword.iskeyword(cleaned) or cleaned in _FORBIDDEN_KEYWORDS else cleaned
    if taken is None:
        return candidate
    if candidate not in taken:
        taken.add(candidate)
        return candidate
    idx = 2
    while f"{candidate}_{idx}" in taken:
        idx += 1
    unique = f"{candidate}_{idx}"
    taken.add(unique)
    return unique


def build_safe_ident_map(symbols: Iterable[str]) -> dict[str, str]:
    """Build a deterministic bijective mapping from original symbols to safe Python identifiers."""
    ordered = list(dict.fromkeys(symbols))
    taken: set[str] = set()
    mapping: dict[str, str] = {}
    for sym in ordered:
        if not keyword.iskeyword(sym) and sym not in _FORBIDDEN_KEYWORDS and sym.isidentifier():
            mapping[sym] = sym
            taken.add(sym)
    for sym in ordered:
        if sym not in mapping:
            mapping[sym] = to_safe_py_ident(sym, taken=taken)
    return mapping


def _find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Unbalanced '{{' in expression: {text!r}")


def _replace_frac(text: str) -> str:
    while (match := _FRAC_RE.search(text)) is not None:
        idx = match.end()
        if idx >= len(text) or text[idx] != "{":
            raise ValueError(f"Expected '{{' after \\frac in expression: {text!r}")
        num_end = _find_matching_brace(text, idx)
        num = _replace_frac(text[idx + 1 : num_end])
        den_start = num_end + 1
        while den_start < len(text) and text[den_start].isspace():
            den_start += 1
        if den_start >= len(text) or text[den_start] != "{":
            raise ValueError(f"Expected denominator '{{...}}' in \\frac: {text!r}")
        den_end = _find_matching_brace(text, den_start)
        den = _replace_frac(text[den_start + 1 : den_end])
        text = text[: match.start()] + f"(({num})/({den}))" + text[den_end + 1 :]
    return text


def _replace_braced(text: str, pattern: re.Pattern[str], prefix: str, suffix: str) -> str:
    while (match := pattern.search(text)) is not None:
        idx = match.end()
        if idx >= len(text) or text[idx] != "{":
            text = text[: match.start()] + prefix + text[idx:]
            continue
        arg_end = _find_matching_brace(text, idx)
        arg = _replace_braced(text[idx + 1 : arg_end], pattern, prefix, suffix)
        text = text[: match.start()] + f"{prefix}{arg}{suffix}" + text[arg_end + 1 :]
    return text


def _replace_powers_and_subscripts(text: str) -> str:
    while (match := re.search(r"([A-Za-z_][A-Za-z0-9_]*)_\{", text)) is not None:
        end_idx = _find_matching_brace(text, match.end() - 1)
        sub_clean = re.sub(r"[\s\\]+", "_", text[match.end() : end_idx].strip()).strip("_")
        text = text[: match.start()] + f"{match.group(1)}_{sub_clean}" + text[end_idx + 1 :]
    while (idx := text.find("^{")) != -1:
        end_idx = _find_matching_brace(text, idx + 1)
        text = text[:idx] + f"**({text[idx + 2 : end_idx]})" + text[end_idx + 1 :]
    return re.sub(r"\^\s*([+-]?(?:\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*))", r"**(\1)", text)


def _pre_security_check(expr_str: str) -> None:
    if not expr_str or not expr_str.strip():
        raise UnsafeExpressionError("Expression is empty.")
    if "__" in expr_str:
        raise UnsafeExpressionError("Dunder tokens ('__') are not allowed.")
    for bad_ch in ("[", "]", ";", ":", "=", '"', "'", "`", "@", "#"):
        if bad_ch in expr_str:
            raise UnsafeExpressionError(f"Disallowed character {bad_ch!r} in expression.")
    # Block identifier attribute access (e.g. os.system, a.b) while allowing floats like 0.4, 1.5e-3.
    if re.search(r"(?<![0-9])\.[A-Za-z_]|[A-Za-z_]\.[A-Za-z_]", expr_str):
        raise UnsafeExpressionError("Attribute dot access is not allowed in expressions.")
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", expr_str):
        if match.group(1) in _FORBIDDEN_KEYWORDS:
            raise UnsafeExpressionError(f"Disallowed keyword {match.group(1)!r} in expression.")


def normalize_latex_expression(expr_str: str) -> str:
    """Normalize LaTeX and Unicode math notation into clean infix arithmetic syntax."""
    if not expr_str or not expr_str.strip():
        raise UnsafeExpressionError("Expression is empty.")

    s = re.sub(r"^\$\$|\$\$$", "", expr_str.strip()).strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()

    # Strip harmless LaTeX spacing/sizing tokens before security check so \; and \: pass.
    for token in (r"\left", r"\right", r"\,", r"\;", r"\:", r"\!", r"\quad", r"\qquad", r"\ "):
        s = s.replace(token, " ")
    s = s.replace(r"\%", "")
    _pre_security_check(s)

    s = s.translate(_UNICODE_OPS_MAP)
    s = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: f"**({m.group(1).translate(_SUPERSCRIPT_MAP)})", s)
    for uni_ch, ascii_name in GREEK_UNICODE_MAP.items():
        if uni_ch in s:
            s = s.replace(uni_ch, f" {ascii_name} ")

    s = _replace_braced(s, _LATEX_WRAPPER_RE, "", "")
    s = _replace_frac(s)
    s = _replace_braced(s, _SQRT_RE, "sqrt(", ")")
    s = _LATEX_TOKEN_RE.sub(lambda m: f" {_LATEX_TOKEN_MAP[m.group(1)]} ", s)
    s = _replace_powers_and_subscripts(s)

    if unknown_cmds := re.findall(r"\\[A-Za-z]+", s):
        raise ValueError(f"Unsupported LaTeX command(s): {', '.join(sorted(set(unknown_cmds)))}")
    if "{" in s or "}" in s:
        raise UnsafeExpressionError(f"Unexpected braces remaining in normalized expression: {s!r}")
    return s.strip()


def _split_symbol_product(token: str, known_set: set[str]) -> list[str] | None:
    """Decompose a concatenated token like 'SI' into ['S', 'I'] iff every piece is a known symbol."""
    if len(token) < 2 or token in known_set or token in ALLOWED_FUNCTIONS or token in ALLOWED_CONSTANTS:
        return None
    symbols_sorted = sorted((k for k in known_set if k), key=len, reverse=True)
    dp: list[list[str] | None] = [[]] + [None] * len(token)
    for i in range(len(token)):
        if dp[i] is None:
            continue
        for sym in symbols_sorted:
            if token.startswith(sym, i) and dp[i + len(sym)] is None:
                dp[i + len(sym)] = [*dp[i], sym]  # type: ignore[misc]
    result = dp[len(token)]
    return result if result and len(result) >= 2 else None


def _insert_implicit_multiplication(normalized: str, known_set: set[str]) -> str:
    """Insert explicit '*' operators using token rules (safer than SymPy implicit_multiplication)."""
    raw_tokens: list[tuple[str, str]] = []
    for m in _TOKEN_RE.finditer(normalized):
        kind, val = m.lastgroup or "IDENT", m.group()
        if kind == "WS":
            continue
        if kind == "OTHER":
            raise UnsafeExpressionError(f"Unexpected character {val!r} in expression.")
        if kind == "IDENT":
            if val in _FORBIDDEN_KEYWORDS:
                raise UnsafeExpressionError(f"Disallowed keyword {val!r} in expression.")
            if (split := _split_symbol_product(val, known_set)) is not None:
                for idx, part in enumerate(split):
                    if idx > 0:
                        raw_tokens.append(("OP", "*"))
                    raw_tokens.append(("IDENT", part))
                continue
        raw_tokens.append((kind, val))

    if not raw_tokens:
        raise UnsafeExpressionError("Expression contains no tokens.")

    out: list[str] = []
    for i, (kind, val) in enumerate(raw_tokens):
        if i > 0:
            pk, pv = raw_tokens[i - 1]
            prev_is_func = pk == "IDENT" and pv in ALLOWED_FUNCTIONS and pv not in known_set
            if (
                (pk == "NUMBER" and (kind == "IDENT" or val == "("))
                or (pv == ")" and (kind in ("NUMBER", "IDENT") or val == "("))
                or (pk == "IDENT" and not prev_is_func and (kind in ("IDENT", "NUMBER") or val == "("))
            ):
                out.append("*")
        out.append(val)
    return "".join(out)


def parse_math_expression(
    expr_str: str,
    known_symbols: Iterable[str],
    state_variables: Iterable[str] | None = None,
    time_variable: str = "t",
) -> sp.Expr:
    """Safely parse a LaTeX or infix math expression into a SymPy expression.

    Guards against code injection, SymPy built-in collisions (S, E, I, N, C, O, Q, beta, gamma),
    and Python reserved keywords used as math symbols (e.g., lambda).
    """
    symbol_list = list(dict.fromkeys(s for s in known_symbols if s))
    known_set = set(symbol_list)

    normalized = normalize_latex_expression(expr_str)
    # Strip ODE time-argument notation like u(t) / C_central(t) before implicit multiplication.
    if state_variables and time_variable:
        sv_list = sorted({s for s in state_variables if s}, key=len, reverse=True)
        if sv_list:
            sv_pat = "|".join(re.escape(s) for s in sv_list)
            t_pat = re.escape(time_variable)
            normalized = re.sub(rf"\b({sv_pat})\s*\(\s*{t_pat}\s*\)", r" \1 ", normalized)
    infix = _insert_implicit_multiplication(normalized, known_set)

    # Alias keyword tokens even when undeclared so validator emits UNDECLARED_SYMBOL, not SyntaxError.
    all_for_map = list(symbol_list)
    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", infix):
        if keyword.iskeyword(tok) and tok not in all_for_map:
            all_for_map.append(tok)
    safe_map = build_safe_ident_map(all_for_map)
    keyword_items = {orig: safe for orig, safe in safe_map.items() if orig != safe}
    parse_ready = (
        re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", lambda m: keyword_items.get(m.group(0), m.group(0)), infix)
        if keyword_items
        else infix
    )

    # Known symbols override whitelisted constants/functions so e.g. 'gamma' stays a Symbol.
    local_dict: dict[str, object] = {**ALLOWED_CONSTANTS, **ALLOWED_FUNCTIONS}
    for orig, safe in safe_map.items():
        local_dict[safe] = sp.Symbol(orig, real=True)

    global_dict: dict[str, object] = {
        "__builtins__": {},
        "Symbol": sp.Symbol,
        "Integer": sp.Integer,
        "Float": sp.Float,
        "Rational": sp.Rational,
    }

    try:
        expr = parse_expr(
            parse_ready,
            local_dict=local_dict,
            global_dict=global_dict,
            transformations=standard_transformations,
            evaluate=True,
        )
    except UnsafeExpressionError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not parse expression {expr_str!r} (normalized: {infix!r}): {exc}") from exc

    if not isinstance(expr, sp.Basic):
        raise ValueError(f"Expression did not evaluate to a symbolic math object: {expr_str!r}")

    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Function) and not isinstance(node, _ALLOWED_SYMPY_FUNCS):
            raise UnsafeExpressionError(f"Disallowed function call in AST: {type(node).__name__}")
    return sp.sympify(expr)
