"""Deterministic offline heuristic extractor for ODE papers (zero API keys required)."""

from __future__ import annotations

import re

from reprolab.math_compiler.latex_parser import GREEK_UNICODE_MAP, parse_math_expression
from reprolab.math_compiler.validator import extract_canonical_time_unit
from reprolab.pdf import ParsedPDF
from reprolab.schemas import (
    DomainType,
    EquationSpec,
    ExtractedFigure,
    ExtractionMetadata,
    FigureSpec,
    ModelIR,
    PaperMetadata,
    ParameterSpec,
    StateVariable,
)

_ODE_PATTERNS = (
    re.compile(r"\\?[dt]?frac\{\s*d\s*([A-Za-z][A-Za-z0-9_]*)\s*\}\{\s*d\s*([A-Za-z])\s*\}\s*=\s*(.+)$"),
    re.compile(r"^\s*d\s*([A-Za-z][A-Za-z0-9_]*)\s*/\s*d\s*([A-Za-z])\s*=\s*(.+)$"),
    re.compile(r"^\s*d\s*/\s*d\s*([A-Za-z])\s*\(\s*([A-Za-z][A-Za-z0-9_]*)\s*\)\s*=\s*(.+)$"),
    re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*'\s*\(\s*([A-Za-z])\s*\)\s*=\s*(.+)$"),
)

_IC_PAREN_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\s*\(\s*0(?:\.0+)?\s*\)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_IC_SUB_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)_0\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_PARAM_LINE_RE = re.compile(
    r"(?:^|[,;|]\s*)\\?([A-Za-z][A-Za-z0-9_]*)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?:\s*(?:\(([^)]+)\)|([A-Za-z]+(?:\s*\^?\s*-?\d+)?(?:/[A-Za-z]+)?|1/[A-Za-z]+|/[\w]+)))?"
)
_TABLE_PARAM_RE = re.compile(
    r"^\s*\\?([A-Za-z][A-Za-z0-9_]*)\s*[|\t ]+\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:[|\t ]+\s*([^\s|,]+))?"
)
_TIME_UNIT_GROUP = r"(seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h|days?|d|weeks?|wks?|years?|yrs?)?"
_TIME_SPAN_PATTERNS = (
    re.compile(rf"\bt\s*(?:∈|in)\s*\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]\s*{_TIME_UNIT_GROUP}", re.I),
    re.compile(rf"\b(?:from\s+)?t\s*=\s*(\d+(?:\.\d+)?)\s*(?:to|–|-)\s*(\d+(?:\.\d+)?)\s*{_TIME_UNIT_GROUP}", re.I),
    re.compile(rf"\btime\s*(?:horizon|span|range)\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:to|–|-|,)\s*(\d+(?:\.\d+)?)\s*{_TIME_UNIT_GROUP}", re.I),
)
_TIME_UNIT_RE = re.compile(r"\btime\s*(?:\(\s*|\bin\s+)(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|years?)\b", re.I)

_UNIT_STOPWORDS = {"and", "or", "the", "for", "with", "from", "is", "are", "where", "in", "at", "of", "to", "initial", "rate", "constant", "population", "total", "value", "values"}
_DOMAIN_KEYWORDS: tuple[tuple[DomainType, tuple[str, ...]], ...] = (
    ("epidemiology", ("epidemi", "seir", "infectious", "susceptible", "outbreak", "transmission", "r0")),
    ("pharmacokinetics", ("pharmacokinet", "compartment", "clearance", "bioavail", "plasma", "drug concentration", "dosing")),
    ("ecology", ("predator", "prey", "lotka", "volterra", "ecolog", "carrying capacity")),
    ("physics", ("oscillator", "pendulum", "velocity", "momentum", "harmonic", "physics")),
    ("biology", ("biomodels", "protein", "mrna", "enzyme", "kinetics", "signaling", "degradation", "tumor")),
)


def _normalize_text(text: str) -> str:
    s = text.translate(str.maketrans("−–—×·", "---**"))
    for g, name in GREEK_UNICODE_MAP.items():
        if g in s:
            s = s.replace(g, name)
    return s


def _infer_domain(text: str) -> DomainType:
    low = text.lower()
    return next((dom for dom, kws in _DOMAIN_KEYWORDS if any(k in low for k in kws)), "other")


def _select_target_figure(figures: list[ExtractedFigure]) -> FigureSpec | None:
    if not figures:
        return None
    kws = ("simulation", "dynamics", "trajectory", "time", "concentration", "population", "curve", "plot", "figure 1", "fig. 1")
    best = max(figures, key=lambda f: (sum(k in f.caption.lower() for k in kws), f.width * f.height))
    m = re.match(r"((?:Figure|Fig\.?)\s+\d+[A-Za-z]?)", best.caption, re.I)
    return FigureSpec(
        figure_id=best.figure_id,
        label=m.group(1) if m else best.figure_id,
        caption=best.caption,
        page_number=best.page_number,
        image_path=best.image_path,
        image_base64=best.image_base64,
    )


def _clean_unit(unit: str | None) -> str | None:
    if not unit:
        return None
    u = unit.strip().strip(".,;()[]")
    if not u or u.lower() in _UNIT_STOPWORDS or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", u):
        return None
    return u


def _canonical_time(raw: str | None) -> str | None:
    info = extract_canonical_time_unit(raw)
    return info[0] if info else None


def extract_heuristic(parsed_pdf: ParsedPDF) -> ModelIR:
    """Extract a ModelIR from a ParsedPDF offline using regex patterns and SymPy symbol discovery."""
    text = _normalize_text(parsed_pdf.full_text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    title = parsed_pdf.title_hint or next((ln for ln in lines if not ln.startswith("--- PAGE")), "Untitled ODE Paper")
    if title.startswith("--- PAGE"):
        title = next((ln for ln in lines if not ln.startswith("--- PAGE")), "Untitled ODE Paper")

    equations: list[EquationSpec] = []
    state_order: list[str] = []
    time_var = "t"
    seen_targets: set[str] = set()
    for line in lines:
        if line.lower().startswith(("figure ", "fig.", "table ")):
            continue
        for idx, pat in enumerate(_ODE_PATTERNS):
            if not (m := pat.match(line)):
                continue
            t_sym, var, rhs_raw = (m.group(1), m.group(2), m.group(3)) if idx == 2 else (m.group(2), m.group(1), m.group(3))
            rhs = re.sub(r"\s+\(\d+[a-z]?\)\s*$", "", rhs_raw.strip()).rstrip(".,;").strip()
            if var not in seen_targets and rhs:
                time_var = t_sym
                seen_targets.add(var)
                state_order.append(var)
                equations.append(EquationSpec(target_variable=var, rhs_latex=rhs, source_quote=line))
            break

    ics: dict[str, float] = {}
    for line in lines:
        for m in _IC_PAREN_RE.finditer(line):
            ics[m.group(1)] = float(m.group(2))
        for m in _IC_SUB_RE.finditer(line):
            ics.setdefault(m.group(1), float(m.group(2)))

    param_values: dict[str, tuple[float, str | None, str]] = {}
    reserved = set(state_order) | {time_var, "d", "t", "y", "x", "e", "fig", "page", "table", "eq"}
    for line in lines:
        if any(pat.match(line) for pat in _ODE_PATTERNS):
            continue
        for m in _PARAM_LINE_RE.finditer(line):
            sym, unit = m.group(1), _clean_unit(m.group(3) or m.group(4))
            if sym not in reserved and (sym not in param_values or (param_values[sym][1] is None and unit is not None)):
                param_values[sym] = (float(m.group(2)), unit, line)
        if (tm := _TABLE_PARAM_RE.match(line)) and not re.match(r"^(?:figure|fig|table|page|eq)", tm.group(1), re.I):
            sym, unit = tm.group(1), _clean_unit(tm.group(3))
            if sym not in reserved and (sym not in param_values or (param_values[sym][1] is None and unit is not None)):
                param_values[sym] = (float(tm.group(2)), unit, line)

    known_candidates = list(dict.fromkeys([*state_order, *param_values.keys(), time_var]))
    referenced: set[str] = set()
    for eq in equations:
        try:
            expr = parse_math_expression(
                eq.rhs_latex,
                known_candidates,
                state_variables=state_order,
                time_variable=time_var,
            )
            eq.rhs_sympy = str(expr)
            referenced.update(s.name for s in expr.free_symbols)
        except Exception:
            referenced.update(
                tok
                for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", eq.rhs_latex)
                if tok not in ("exp", "log", "ln", "sin", "cos", "tan", "sqrt", "frac", "dfrac", "tfrac")
            )

    param_symbols = sorted((s for s in referenced if s not in seen_targets and s != time_var), key=lambda s: (s not in param_values, s))
    parameters = [
        ParameterSpec(symbol=s, name=s, value=param_values[s][0], unit=param_values[s][1], source_quote=param_values[s][2])
        if s in param_values
        else ParameterSpec(symbol=s, name=s, value=None)
        for s in param_symbols
    ]
    state_variables = [StateVariable(symbol=s, name=s, initial_value=ics.get(s)) for s in state_order]

    time_span: tuple[float, float] = (0.0, 100.0)
    time_unit: str | None = None
    for pat in _TIME_SPAN_PATTERNS:
        if m := pat.search(text):
            t0, t1 = float(m.group(1)), float(m.group(2))
            if t1 > t0:
                time_span = (t0, t1)
            if m.lastindex and m.lastindex >= 3 and m.group(3):
                time_unit = _canonical_time(m.group(3))
            break
    if time_unit is None and (um := _TIME_UNIT_RE.search(text)):
        time_unit = _canonical_time(um.group(1))

    confidence = 0.2
    if equations:
        confidence = 0.78 if all(p.value is not None for p in parameters) and all(sv.initial_value is not None for sv in state_variables) else 0.55
    notes = ["Extracted offline via deterministic heuristic parser."]
    if not equations:
        notes.append("No ODE equations matched heuristic patterns; try an LLM extractor or manual edit.")

    return ModelIR(
        paper=PaperMetadata(title=title, domain=_infer_domain(text)),
        time_variable=time_var,
        time_unit=time_unit,
        time_span=time_span,
        state_variables=state_variables,
        parameters=parameters,
        equations=equations,
        target_figure=_select_target_figure(parsed_pdf.figures),
        extraction_metadata=ExtractionMetadata(extractor="heuristic", confidence=confidence, notes=notes),
    )
