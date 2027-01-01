"""Deterministic offline heuristic extractor for ODE papers (zero API keys required)."""

from __future__ import annotations

import re

from reprolab.math_compiler.latex_parser import parse_math_expression
from reprolab.pdf.parser import ParsedPDF
from reprolab.schemas.model_ir import (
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

# Matches ODE forms like:
#   dS/dt = -beta * S * I / N
#   \frac{dS}{dt} = -\frac{\beta S I}{N}
#   d/dt(C_central) = ...
#   Prey'(t) = alpha * Prey - beta * Prey * Predator
_ODE_PATTERNS = [
    re.compile(r"\\?[dt]?frac\{\s*d\s*([A-Za-z][A-Za-z0-9_]*)\s*\}\{\s*d\s*([A-Za-z])\s*\}\s*=\s*(.+)$"),
    re.compile(r"^\s*d\s*([A-Za-z][A-Za-z0-9_]*)\s*/\s*d\s*([A-Za-z])\s*=\s*(.+)$"),
    re.compile(r"^\s*d\s*/\s*d\s*([A-Za-z])\s*\(\s*([A-Za-z][A-Za-z0-9_]*)\s*\)\s*=\s*(.+)$"),
    re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*'\s*\(\s*([A-Za-z])\s*\)\s*=\s*(.+)$"),
]

# Matches initial conditions like S(0) = 999, C_central(0) = 0.0, I_0 = 1
_IC_PAREN_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_]*)\s*\(\s*0(?:\.0+)?\s*\)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)
_IC_SUB_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_]*)_0\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)

# Matches inline parameter assignment: beta = 0.4 day^-1, \gamma = 0.1 (1/day), lambda = 0.05 hr^-1
_PARAM_LINE_RE = re.compile(
    r"(?:^|[,;|]\s*)\\?([A-Za-z][A-Za-z0-9_]*)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?:\s*(?:\(([^)]+)\)|([A-Za-z]+(?:\s*\^?\s*-?\d+)?(?:/[A-Za-z]+)?|1/[A-Za-z]+|/[\w]+)))?"
)

# Matches table-style line: "beta   0.4   day^-1   Transmission rate" or "beta | 0.4 | day^-1"
_TABLE_PARAM_RE = re.compile(
    r"^\s*\\?([A-Za-z][A-Za-z0-9_]*)\s*[|\t ]+\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:[|\t ]+\s*([^\s|,]+))?"
)

_TIME_SPAN_PATTERNS = [
    re.compile(
        r"\bt\s*(?:∈|in)\s*\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]\s*(seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h|days?|d|weeks?|wks?|years?|yrs?)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:from\s+)?t\s*=\s*(\d+(?:\.\d+)?)\s*(?:to|–|-)\s*(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h|days?|d|weeks?|wks?|years?|yrs?)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\btime\s*(?:horizon|span|range)\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:to|–|-|,)\s*(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h|days?|d|weeks?|wks?|years?|yrs?)?",
        re.IGNORECASE,
    ),
]

_TIME_UNIT_RE = re.compile(
    r"\btime\s*(?:\(\s*|\bin\s+)(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|years?)\b",
    re.IGNORECASE,
)

_GREEK_TO_ASCII = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ρ": "rho",
    "σ": "sigma",
    "τ": "tau",
    "ω": "omega",
    "θ": "theta",
    "κ": "kappa",
    "η": "eta",
    "φ": "phi",
    "ϕ": "phi",
}

_UNIT_STOPWORDS = {
    "and",
    "or",
    "the",
    "for",
    "with",
    "from",
    "is",
    "are",
    "where",
    "in",
    "at",
    "of",
    "to",
    "initial",
    "rate",
    "constant",
    "population",
    "total",
    "value",
    "values",
}


def _normalize_line_greek(line: str) -> str:
    s = line.replace("−", "-").replace("–", "-").replace("—", "-").replace("×", "*").replace("·", "*")
    for g, name in _GREEK_TO_ASCII.items():
        s = s.replace(g, name)
    return s


def _infer_domain(text: str) -> DomainType:
    low = text.lower()
    if any(k in low for k in ("epidemi", "seir", "infectious", "susceptible", "outbreak", "transmission", "r0")):
        return "epidemiology"
    if any(k in low for k in ("pharmacokinet", "compartment", "clearance", "bioavail", "plasma", "drug concentration", "dosing")):
        return "pharmacokinetics"
    if any(k in low for k in ("predator", "prey", "lotka", "volterra", "ecolog", "carrying capacity")):
        return "ecology"
    if any(k in low for k in ("oscillator", "pendulum", "velocity", "momentum", "harmonic", "physics")):
        return "physics"
    if any(k in low for k in ("biomodels", "protein", "mrna", "enzyme", "kinetics", "signaling", "degradation", "tumor")):
        return "biology"
    return "other"


def _select_target_figure(figures: list[ExtractedFigure]) -> FigureSpec | None:
    if not figures:
        return None
    keywords = ("simulation", "dynamics", "trajectory", "time", "concentration", "population", "curve", "plot", "figure 1", "fig. 1")

    def _score(fig: ExtractedFigure) -> tuple[int, int]:
        cap = fig.caption.lower()
        kw_hits = sum(1 for kw in keywords if kw in cap)
        area = fig.width * fig.height
        return (kw_hits, area)

    best = max(figures, key=_score)
    label_match = re.match(r"((?:Figure|Fig\.?)\s+\d+[A-Za-z]?)", best.caption, re.IGNORECASE)
    label = label_match.group(1) if label_match else best.figure_id
    return FigureSpec(
        figure_id=best.figure_id,
        label=label,
        caption=best.caption,
        page_number=best.page_number,
        image_path=best.image_path,
        image_base64=best.image_base64,
    )


def _clean_rhs(rhs: str) -> str:
    s = rhs.strip()
    # Trim trailing equation numbering like "(1)" or "(2a)" or trailing punctuation.
    s = re.sub(r"\s+\(\d+[a-z]?\)\s*$", "", s)
    s = s.rstrip(".,;")
    return s.strip()


def _clean_unit(unit: str | None) -> str | None:
    if not unit:
        return None
    u = unit.strip().strip(".,;()[]")
    if not u or u.lower() in _UNIT_STOPWORDS:
        return None
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", u):
        return None
    return u


def _normalize_time_unit(raw: str | None) -> str | None:
    if not raw:
        return None
    r = raw.strip().lower()
    if r.startswith("sec") or r == "s":
        return "seconds"
    if r.startswith("min"):
        return "minutes"
    if r.startswith("h"):
        return "hours"
    if r.startswith("d"):
        return "days"
    if r.startswith("w"):
        return "weeks"
    if r.startswith("y"):
        return "years"
    return r


class HeuristicModelExtractor:
    """Offline regex + SymPy heuristic extractor for clean ODE manuscripts."""

    name = "heuristic"

    def extract(self, parsed_pdf: ParsedPDF) -> ModelIR:
        text = _normalize_line_greek(parsed_pdf.full_text)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        # Title
        title = parsed_pdf.title_hint or (lines[0] if lines else "Untitled ODE Paper")
        if title.startswith("--- PAGE"):
            title = next((ln for ln in lines if not ln.startswith("--- PAGE")), "Untitled ODE Paper")

        # Equations
        equations: list[EquationSpec] = []
        state_order: list[str] = []
        time_var = "t"
        seen_targets: set[str] = set()

        for line in lines:
            # Skip table headers / caption lines
            if line.lower().startswith(("figure ", "fig.", "table ")):
                continue
            for idx, pat in enumerate(_ODE_PATTERNS):
                m = pat.match(line)
                if not m:
                    continue
                if idx == 2:
                    t_sym, var, rhs_raw = m.group(1), m.group(2), m.group(3)
                else:
                    var, t_sym, rhs_raw = m.group(1), m.group(2), m.group(3)
                if var in seen_targets:
                    break
                rhs = _clean_rhs(rhs_raw)
                if not rhs:
                    break
                time_var = t_sym
                seen_targets.add(var)
                state_order.append(var)
                equations.append(EquationSpec(target_variable=var, rhs_latex=rhs, source_quote=line))
                break

        # Initial conditions
        ics: dict[str, float] = {}
        for line in lines:
            for m in _IC_PAREN_RE.finditer(line):
                sym, val = m.group(1), float(m.group(2))
                ics[sym] = val
            for m in _IC_SUB_RE.finditer(line):
                sym, val = m.group(1), float(m.group(2))
                ics.setdefault(sym, val)

        # Parameters (from table lines and inline assignments)
        param_values: dict[str, tuple[float, str | None, str]] = {}
        reserved_non_params = set(state_order) | {time_var, "d", "t", "y", "x", "e", "fig", "page", "table", "eq"}

        for line in lines:
            # Skip equation lines when scanning parameters
            if any(pat.match(line) for pat in _ODE_PATTERNS):
                continue
            # First scan explicit "name = value [unit]" assignments
            for m in _PARAM_LINE_RE.finditer(line):
                sym = m.group(1)
                if sym in reserved_non_params:
                    continue
                val = float(m.group(2))
                unit = _clean_unit(m.group(3) or m.group(4))
                # Don't overwrite a unit-bearing match with a unitless one
                if sym not in param_values or (param_values[sym][1] is None and unit is not None):
                    param_values[sym] = (val, unit, line)

            # Then scan table rows like "beta | 0.4 | day^-1"
            tm = _TABLE_PARAM_RE.match(line)
            if tm:
                sym = tm.group(1)
                if sym not in reserved_non_params and not re.match(r"^(?:figure|fig|table|page|eq)", sym, re.I):
                    val = float(tm.group(2))
                    unit = _clean_unit(tm.group(3))
                    if sym not in param_values or (param_values[sym][1] is None and unit is not None):
                        param_values[sym] = (val, unit, line)

        # Discover symbols referenced in RHS to keep parameter list accurate
        known_candidates = list(dict.fromkeys(state_order + list(param_values.keys()) + [time_var]))
        referenced_symbols: set[str] = set()
        for eq in equations:
            try:
                expr = parse_math_expression(eq.rhs_latex, known_candidates)
                eq.rhs_sympy = str(expr)
                referenced_symbols.update(s.name for s in expr.free_symbols)
            except Exception:
                # Fallback token discovery if RHS had an extra undeclared parameter
                for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", eq.rhs_latex):
                    if tok not in ("exp", "log", "ln", "sin", "cos", "tan", "sqrt", "frac", "dfrac", "tfrac"):
                        referenced_symbols.add(tok)

        param_symbols = sorted(
            (s for s in referenced_symbols if s not in set(state_order) and s != time_var),
            key=lambda s: (s not in param_values, s),
        )
        # Preserve param values discovered even if referenced_symbols parsing missed one
        parameters: list[ParameterSpec] = []
        for sym in param_symbols:
            if sym in param_values:
                val, unit, quote = param_values[sym]
                parameters.append(
                    ParameterSpec(
                        symbol=sym,
                        name=sym,
                        value=val,
                        value_missing=False,
                        unit=unit,
                        source_quote=quote,
                    )
                )
            else:
                parameters.append(
                    ParameterSpec(
                        symbol=sym,
                        name=sym,
                        value=None,
                        value_missing=True,
                    )
                )

        # State variables
        state_variables: list[StateVariable] = []
        for sym in state_order:
            if sym in ics:
                state_variables.append(
                    StateVariable(symbol=sym, name=sym, initial_value=ics[sym], initial_value_missing=False)
                )
            else:
                state_variables.append(
                    StateVariable(symbol=sym, name=sym, initial_value=None, initial_value_missing=True)
                )

        # Time span and unit
        time_span: tuple[float, float] = (0.0, 100.0)
        time_unit: str | None = None
        for pat in _TIME_SPAN_PATTERNS:
            m = pat.search(text)
            if m:
                t0, t1 = float(m.group(1)), float(m.group(2))
                if t1 > t0:
                    time_span = (t0, t1)
                if m.lastindex and m.lastindex >= 3 and m.group(3):
                    time_unit = _normalize_time_unit(m.group(3))
                break
        if time_unit is None:
            um = _TIME_UNIT_RE.search(text)
            if um:
                time_unit = _normalize_time_unit(um.group(1))

        target_fig = _select_target_figure(parsed_pdf.figures)
        confidence = 0.2
        if equations:
            confidence = 0.55
            if all(p.value is not None for p in parameters) and all(sv.initial_value is not None for sv in state_variables):
                confidence = 0.78

        notes: list[str] = ["Extracted offline via deterministic heuristic parser."]
        if not equations:
            notes.append("No ODE equations matched heuristic patterns; try an LLM extractor or manual edit.")

        return ModelIR(
            paper=PaperMetadata(
                title=title,
                domain=_infer_domain(text),
                abstract_summary=None,
            ),
            time_variable=time_var,
            time_unit=time_unit,
            time_span=time_span,
            state_variables=state_variables,
            parameters=parameters,
            equations=equations,
            target_figure=target_fig,
            extraction_metadata=ExtractionMetadata(
                extractor=self.name,
                model_name=None,
                confidence=confidence,
                notes=notes,
            ),
        )
