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

ALLOWED_CONSTANTS: dict[str, sp.Expr] = {
    "pi": sp.pi,
}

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

_GREEK_UNICODE_MAP = {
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

_GREEK_LATEX_MAP = {
    r"\varepsilon": "epsilon",
    r"\vartheta": "theta",
    r"\varphi": "phi",
    r"\alpha": "alpha",
    r"\beta": "beta",
    r"\gamma": "gamma",
    r"\delta": "delta",
    r"\epsilon": "epsilon",
    r"\zeta": "zeta",
    r"\eta": "eta",
    r"\theta": "theta",
    r"\kappa": "kappa",
    r"\lambda": "lambda",
    r"\mu": "mu",
    r"\nu": "nu",
    r"\xi": "xi",
    r"\rho": "rho",
    r"\sigma": "sigma",
    r"\tau": "tau",
    r"\phi": "phi",
    r"\chi": "chi",
    r"\psi": "psi",
    r"\omega": "omega",
    r"\Gamma": "Gamma",
    r"\Delta": "Delta",
    r"\Lambda": "Lambda",
    r"\Sigma": "Sigma",
    r"\Omega": "Omega",
}

_TOKEN_RE = re.compile(
    r"""
    (?P<NUMBER>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)
    |(?P<OP>\*\*|[+\-*/(),])
    |(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<WS>\s+)
    |(?P<OTHER>.)
    """,
    re.VERBOSE,
)

_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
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
    # Reserve non-keyword names first so e.g. 'lambda' gets 'lambda__2' if 'lambda_' already exists.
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
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Unbalanced '{{' in expression: {text!r}")


def _replace_frac(text: str) -> str:
    """Recursively convert \\frac{num}{den}, \\dfrac{num}{den}, \\tfrac{num}{den}."""
    pattern = re.compile(r"\\[dt]?frac\s*")
    while True:
        match = pattern.search(text)
        if not match:
            break
        start = match.start()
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
        replacement = f"(({num})/({den}))"
        text = text[:start] + replacement + text[den_end + 1 :]
    return text


def _replace_command_with_brace(text: str, command: str, prefix: str, suffix: str) -> str:
    """Replace \\command{arg} with prefix + arg + suffix using balanced braces."""
    pattern = re.compile(rf"\\{command}\s*")
    while True:
        match = pattern.search(text)
        if not match:
            break
        start = match.start()
        idx = match.end()
        if idx >= len(text) or text[idx] != "{":
            # Bare command (e.g. \sqrt x) - leave untouched after stripping slash if needed.
            text = text[:start] + prefix + text[idx:]
            continue
        arg_end = _find_matching_brace(text, idx)
        arg = _replace_command_with_brace(text[idx + 1 : arg_end], command, prefix, suffix)
        text = text[:start] + f"{prefix}{arg}{suffix}" + text[arg_end + 1 :]
    return text


def _replace_latex_wrappers(text: str) -> str:
    """Unwrap \\mathrm{...}, \\text{...}, \\mathit{...}, \\mathbf{...}, \\operatorname{...}."""
    for cmd in ("mathrm", "text", "textit", "textbf", "mathit", "mathbf", "mathsf", "operatorname"):
        text = _replace_command_with_brace(text, cmd, "", "")
    return text


def _replace_powers_and_subscripts(text: str) -> str:
    """Convert braced subscripts k_{max} -> k_max and powers ^{...} -> **(...)."""
    # First handle braced subscripts with balanced braces
    while True:
        match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)_\{", text)
        if not match:
            break
        brace_idx = match.end() - 1
        end_idx = _find_matching_brace(text, brace_idx)
        sub_raw = text[brace_idx + 1 : end_idx].strip()
        sub_clean = re.sub(r"[\s\\]+", "_", sub_raw).strip("_")
        replacement = f"{match.group(1)}_{sub_clean}"
        text = text[: match.start()] + replacement + text[end_idx + 1 :]

    # Handle braced exponents ^{...}
    while True:
        idx = text.find("^{")
        if idx == -1:
            break
        end_idx = _find_matching_brace(text, idx + 1)
        exp_inner = text[idx + 2 : end_idx]
        text = text[:idx] + f"**({exp_inner})" + text[end_idx + 1 :]

    # Handle simple exponents like ^2, ^n, ^-1
    text = re.sub(r"\^\s*([+-]?(?:\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*))", r"**(\1)", text)
    return text


def _pre_security_check(expr_str: str) -> None:
    if not expr_str or not expr_str.strip():
        raise UnsafeExpressionError("Expression is empty.")
    if "__" in expr_str:
        raise UnsafeExpressionError("Dunder tokens ('__') are not allowed.")
    for bad_ch in ("[", "]", ";", ":", "=", '"', "'", "`", "@", "#"):
        if bad_ch in expr_str:
            raise UnsafeExpressionError(f"Disallowed character {bad_ch!r} in expression.")
    # Reject attribute access on identifiers (e.g., os.system or a.b) while permitting 0.4 or 1.5e-3.
    if re.search(r"(?<![0-9])\.[A-Za-z_]|[A-Za-z_]\.[A-Za-z_]", expr_str):
        raise UnsafeExpressionError("Attribute dot access is not allowed in expressions.")
    # Reject forbidden Python builtins/keywords as standalone identifiers.
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", expr_str):
        word = match.group(1)
        if word in _FORBIDDEN_KEYWORDS:
            raise UnsafeExpressionError(f"Disallowed keyword {word!r} in expression.")


def normalize_latex_expression(expr_str: str) -> str:
    """Normalize LaTeX and Unicode math notation into clean infix arithmetic syntax."""
    if not expr_str or not expr_str.strip():
        raise UnsafeExpressionError("Expression is empty.")

    s = expr_str.strip()
    # Remove enclosing display/inline math delimiters if present.
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()

    # Strip harmless LaTeX spacing/sizing tokens BEFORE security check so \; and \: pass.
    for token in (r"\left", r"\right", r"\,", r"\;", r"\:", r"\!", r"\quad", r"\qquad", r"\ "):
        s = s.replace(token, " ")
    s = s.replace(r"\%", "")
    # Reject raw backticks/quotes/dunders/semicolons/etc.
    _pre_security_check(s)

    # Unicode operator & Greek normalization
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("×", "*").replace("·", "*").replace("∗", "*").replace("⋅", "*")
    s = s.replace("÷", "/")
    s = s.translate(_SUBSCRIPT_MAP)
    s = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: f"**({m.group(1).translate(_SUPERSCRIPT_MAP)})", s)
    for uni_ch, ascii_name in _GREEK_UNICODE_MAP.items():
        s = s.replace(uni_ch, f" {ascii_name} ")

    # Unwrap styling commands and replace nested fractions & square roots
    s = _replace_latex_wrappers(s)
    s = _replace_frac(s)
    s = _replace_command_with_brace(s, "sqrt", "sqrt(", ")")
    # Replace \exp{x} style or \exp(x)
    s = re.sub(r"\\exp\b", " exp ", s)
    s = re.sub(r"\\ln\b", " ln ", s)
    s = re.sub(r"\\log\b", " log ", s)
    s = re.sub(r"\\sin\b", " sin ", s)
    s = re.sub(r"\\cos\b", " cos ", s)
    s = re.sub(r"\\tan\b", " tan ", s)
    s = re.sub(r"\\pi\b", " pi ", s)
    s = re.sub(r"\\max\b", " max ", s)
    s = re.sub(r"\\min\b", " min ", s)
    s = s.replace(r"\cdot", " * ").replace(r"\times", " * ").replace(r"\div", " / ")

    for cmd in sorted(_GREEK_LATEX_MAP, key=len, reverse=True):
        s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", f" {_GREEK_LATEX_MAP[cmd]} ", s)

    # Convert e^{...} cleanly to exp(...) before general power handling if applicable
    s = _replace_powers_and_subscripts(s)

    # Clean up remaining braces that may wrap function args like exp{...} or simple groups.
    if "\\" in s:
        # Unknown LaTeX command left over (e.g., \text leftover or unsupported macro).
        unknown_cmds = re.findall(r"\\[A-Za-z]+", s)
        if unknown_cmds:
            raise ValueError(f"Unsupported LaTeX command(s): {', '.join(sorted(set(unknown_cmds)))}")
    if "{" in s or "}" in s:
        raise UnsafeExpressionError(f"Unexpected braces remaining in normalized expression: {s!r}")

    return s.strip()


def _split_symbol_product(token: str, known_set: set[str]) -> list[str] | None:
    """Decompose a concatenated token like 'SI' into ['S', 'I'] iff every piece is a known symbol."""
    if not token or token in known_set or token in ALLOWED_FUNCTIONS or token in ALLOWED_CONSTANTS:
        return None
    if len(token) < 2:
        return None
    symbols_sorted = sorted((k for k in known_set if k), key=len, reverse=True)
    if not symbols_sorted:
        return None

    n = len(token)
    dp: list[list[str] | None] = [None] * (n + 1)
    dp[0] = []
    for i in range(n):
        if dp[i] is None:
            continue
        for sym in symbols_sorted:
            if token.startswith(sym, i):
                end = i + len(sym)
                if dp[end] is None:
                    dp[end] = dp[i] + [sym]  # type: ignore[operator]
    if dp[n] is not None and len(dp[n]) >= 2:  # type: ignore[arg-type]
        return dp[n]
    return None


def _insert_implicit_multiplication(normalized: str, known_set: set[str]) -> str:
    """Insert explicit '*' operators using token rules (safer than SymPy implicit_multiplication)."""
    raw_tokens: list[tuple[str, str]] = []
    for m in _TOKEN_RE.finditer(normalized):
        kind = m.lastgroup
        val = m.group()
        if kind == "WS":
            continue
        if kind == "OTHER":
            raise UnsafeExpressionError(f"Unexpected character {val!r} in expression.")
        if kind == "IDENT":
            # Re-check forbidden words after normalization (e.g. from \mathrm{import})
            if val in _FORBIDDEN_KEYWORDS:
                raise UnsafeExpressionError(f"Disallowed keyword {val!r} in expression.")
            split = _split_symbol_product(val, known_set)
            if split is not None:
                for idx, part in enumerate(split):
                    if idx > 0:
                        raw_tokens.append(("OP", "*"))
                    raw_tokens.append(("IDENT", part))
                continue
        raw_tokens.append((kind or "IDENT", val))

    if not raw_tokens:
        raise UnsafeExpressionError("Expression contains no tokens.")

    out: list[str] = []
    for i, (kind, val) in enumerate(raw_tokens):
        if i > 0:
            prev_kind, prev_val = raw_tokens[i - 1]
            prev_is_func = (
                prev_kind == "IDENT"
                and prev_val in ALLOWED_FUNCTIONS
                and prev_val not in known_set
            )
            need_mul = False
            if prev_kind == "NUMBER" and (kind == "IDENT" or val == "("):
                need_mul = True
            elif prev_val == ")" and (kind in ("NUMBER", "IDENT") or val == "("):
                need_mul = True
            elif prev_kind == "IDENT" and not prev_is_func:
                if kind in ("IDENT", "NUMBER") or val == "(":
                    need_mul = True
            if need_mul:
                out.append("*")
        out.append(val)

    return "".join(out)


def _rewrite_reserved_identifiers(infix: str, safe_map: dict[str, str]) -> str:
    """Replace Python reserved-keyword symbols (e.g. 'lambda') with safe aliases before parse_expr."""
    keyword_items = {orig: safe for orig, safe in safe_map.items() if orig != safe}
    if not keyword_items:
        return infix

    def _sub(match: re.Match[str]) -> str:
        word = match.group(0)
        return keyword_items.get(word, word)

    return re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _sub, infix)


def _audit_sympy_ast(expr: sp.Expr) -> None:
    """Ensure only whitelisted math functions appear in the parsed SymPy AST."""
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Function):
            if not isinstance(node, _ALLOWED_SYMPY_FUNCS):
                raise UnsafeExpressionError(f"Disallowed function call in AST: {type(node).__name__}")


def parse_math_expression(expr_str: str, known_symbols: Iterable[str]) -> sp.Expr:
    """Safely parse a LaTeX or infix math expression into a SymPy expression.

    Guards against:
    - arbitrary code injection (strict pre-check, empty builtins, post-parse AST whitelist),
    - SymPy built-in collisions (S, E, I, N, C, O, Q, beta, gamma),
    - Python reserved keywords used as math symbols (e.g., lambda).
    """
    symbol_list = list(dict.fromkeys(s for s in known_symbols if s))
    known_set = set(symbol_list)

    normalized = normalize_latex_expression(expr_str)
    infix = _insert_implicit_multiplication(normalized, known_set)

    # Include 'lambda' in safe_map if it appears even when undeclared so validator reports
    # UNDECLARED_SYMBOL instead of a confusing Python SyntaxError.
    all_for_map = list(symbol_list)
    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", infix):
        if keyword.iskeyword(tok) and tok not in all_for_map:
            all_for_map.append(tok)
    safe_map = build_safe_ident_map(all_for_map)
    parse_ready = _rewrite_reserved_identifiers(infix, safe_map)

    local_dict: dict[str, object] = {}
    # Whitelist math constants and functions first; known_symbols override them so e.g.
    # 'gamma' or 'beta' (or even 'min') are always treated as symbols if declared.
    local_dict.update(ALLOWED_CONSTANTS)
    local_dict.update(ALLOWED_FUNCTIONS)
    for orig, safe in safe_map.items():
        local_dict[safe] = sp.Symbol(orig, real=True)

    # Provide only minimal SymPy constructors in global_dict; block Python builtins and
    # SymPy single-letter singletons (S, E, I, N, C, O, Q).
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

    _audit_sympy_ast(expr)
    return sp.sympify(expr)
