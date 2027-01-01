"""Versioned Pydantic v2 contracts shared across Person 1, Person 2, and Person 3."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0.0"

DomainType = Literal[
    "epidemiology",
    "pharmacokinetics",
    "ecology",
    "physics",
    "biology",
    "other",
]
SolverType = Literal["RK45", "Radau", "BDF"]
IssueSeverity = Literal["error", "warning", "info"]


class PaperMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    authors: list[str] = Field(default_factory=list)
    source_id: str | None = None
    domain: DomainType = "other"
    abstract_summary: str | None = None


class StateVariable(BaseModel):
    model_config = ConfigDict(extra="ignore")

    symbol: str = Field(..., min_length=1)
    name: str
    initial_value: float | None = None
    unit: str | None = None
    description: str | None = None


class ParameterSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    symbol: str = Field(..., min_length=1)
    name: str
    value: float | None = None
    unit: str | None = None
    min_value: float | None = None
    max_value: float | None = None
    description: str | None = None
    source_quote: str | None = None


class EquationSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    target_variable: str = Field(..., min_length=1)
    rhs_latex: str = Field(..., min_length=1)
    rhs_sympy: str | None = None
    source_quote: str | None = None


class FigureSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    figure_id: str
    label: str
    caption: str = ""
    page_number: int = Field(default=1, ge=1)
    x_label: str | None = None
    y_label: str | None = None
    x_bounds: tuple[float, float] | None = None
    y_bounds: tuple[float, float] | None = None
    plotted_variables: list[str] = Field(default_factory=list)
    image_path: str | None = None
    image_base64: str | None = None


class ExtractionMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")

    extractor: str = "manual"
    model_name: str | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    notes: list[str] = Field(default_factory=list)


class ModelIR(BaseModel):
    """Canonical Intermediate Representation for a continuous-time ODE model."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = SCHEMA_VERSION
    paper: PaperMetadata
    time_variable: str = "t"
    time_unit: str | None = None
    time_span: tuple[float, float] = (0.0, 100.0)
    state_variables: list[StateVariable] = Field(default_factory=list)
    parameters: list[ParameterSpec] = Field(default_factory=list)
    equations: list[EquationSpec] = Field(default_factory=list)
    target_figure: FigureSpec | None = None
    assumptions: list[str] = Field(default_factory=list)
    extraction_metadata: ExtractionMetadata = Field(default_factory=ExtractionMetadata)

    @model_validator(mode="after")
    def _validate_time_span(self) -> "ModelIR":
        t_start, t_end = self.time_span
        if t_end <= t_start:
            raise ValueError(f"time_span end ({t_end}) must be greater than start ({t_start})")
        return self


class ValidationIssue(BaseModel):
    severity: IssueSeverity
    code: str
    message: str
    symbol: str | None = None
    suggestion: str | None = None


class ConservationLaw(BaseModel):
    expression: str
    variables: list[str]
    initial_total: float | None = None


class ValidationReport(BaseModel):
    is_valid: bool
    is_simulatable: bool
    canonical_equations: dict[str, str] = Field(default_factory=dict)
    canonical_latex: dict[str, str] = Field(default_factory=dict)
    jacobian_symbolic: list[list[str]] = Field(default_factory=list)
    conservation_laws: list[ConservationLaw] = Field(default_factory=list)
    missing_parameters: list[str] = Field(default_factory=list)
    missing_initial_conditions: list[str] = Field(default_factory=list)
    recommended_solver: SolverType = "RK45"
    issues: list[ValidationIssue] = Field(default_factory=list)


class ExtractedFigure(BaseModel):
    figure_id: str
    page_number: int = Field(..., ge=1)
    caption: str = ""
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    bbox: tuple[float, float, float, float]
    source_type: Literal["raster", "vector_crop"]
    image_path: str | None = None
    image_base64: str | None = None


class ExtractionResponse(BaseModel):
    session_id: str
    model_ir: ModelIR
    figures: list[ExtractedFigure] = Field(default_factory=list)
    validation: ValidationReport
    raw_text_preview: str = ""


class PreviewSimulationRequest(BaseModel):
    model_ir: ModelIR
    parameter_overrides: dict[str, float] = Field(default_factory=dict)
    initial_overrides: dict[str, float] = Field(default_factory=dict)
    num_points: int = Field(default=250, ge=10, le=2000)
    method: Literal["auto", "RK45", "Radau", "BDF"] = "auto"


class PreviewSimulationResponse(BaseModel):
    t: list[float] = Field(default_factory=list)
    series: dict[str, list[float]] = Field(default_factory=dict)
    summary: dict[str, dict[str, float]] = Field(default_factory=dict)
    solver_used: str = "RK45"
    success: bool
    message: str | None = None
    conservation_drift: dict[str, float] = Field(default_factory=dict)


class NotebookExportRequest(BaseModel):
    model_ir: ModelIR
    parameter_overrides: dict[str, float] = Field(default_factory=dict)
    initial_overrides: dict[str, float] = Field(default_factory=dict)
    replication_metrics: dict[str, float] | None = None


# --- Figure digitization ------------------------------------------------------------------------

AxisScale = Literal["linear", "log"]


class PlotFrame(BaseModel):
    """Pixel position of the plot's axis lines; the origin is the image's top-left corner."""

    left: float
    top: float
    right: float
    bottom: float

    @model_validator(mode="after")
    def _validate_extent(self) -> "PlotFrame":
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError("Plot frame must have right > left and bottom > top.")
        return self


class AxisCalibration(BaseModel):
    """Maps a pixel coordinate to data units: ``value = slope * pixel + intercept``.

    On a log axis the same line gives ``log10(value)``.
    """

    slope: float
    intercept: float
    scale: AxisScale = "linear"
    source: Literal["tick_labels", "manual"]
    bounds: tuple[float, float] = Field(..., description="Data values at the two frame edges (min, max).")


class DigitizedCurve(BaseModel):
    curve_id: str
    color_hex: str
    label: str | None = Field(default=None, description="Legend text printed next to this curve's colour.")
    x: list[float]
    y: list[float]


class DigitizedFigure(BaseModel):
    image_width: int = Field(..., ge=1)
    image_height: int = Field(..., ge=1)
    frame: PlotFrame
    x_axis: AxisCalibration
    y_axis: AxisCalibration
    curves: list[DigitizedCurve] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DigitizeRequest(BaseModel):
    """A figure image plus optional manual corrections for anything auto-detection gets wrong.

    ``x_bounds`` and ``y_bounds`` are the values at the frame edges, not the range of the data.
    """

    image_base64: str = Field(..., min_length=1)
    frame: PlotFrame | None = None
    x_bounds: tuple[float, float] | None = None
    y_bounds: tuple[float, float] | None = None
    x_scale: AxisScale = "linear"
    y_scale: AxisScale = "linear"


# --- Replication scoring ------------------------------------------------------------------------


class ReplicationRequest(BaseModel):
    model_ir: ModelIR
    figure: DigitizedFigure
    parameter_overrides: dict[str, float] = Field(default_factory=dict)
    initial_overrides: dict[str, float] = Field(default_factory=dict)
    curve_assignment: dict[str, str] = Field(
        default_factory=dict, description="Optional curve_id -> state variable symbol pins."
    )


class CurveScore(BaseModel):
    curve_id: str
    variable: str
    r_squared: float
    rmse: float = Field(..., description="In the units of the figure's y axis.")
    nrmse: float = Field(..., description="RMSE divided by the published curve's range.")
    observed_peak_time: float | None = None
    simulated_peak_time: float | None = None
    peak_time_error: float | None = None
    overlay_pixels: list[tuple[float, float]] = Field(
        default_factory=list, description="Simulated curve in image pixels, ready to draw over the figure."
    )


class ReplicationReport(BaseModel):
    status: Literal["verified", "divergent"]
    r_squared: float
    nrmse: float
    curves: list[CurveScore]
    warnings: list[str] = Field(default_factory=list)


# --- Divergence diagnosis -----------------------------------------------------------------------

DivergenceCause = Literal["missing_value", "unit_mismatch", "decimal_typo", "misprinted_value"]


class ValueCorrection(BaseModel):
    symbol: str
    kind: Literal["parameter", "initial_condition"]
    cause: DivergenceCause
    published_value: float | None
    corrected_value: float
    unit: str | None = None
    explanation: str


class FitStep(BaseModel):
    """One optimizer iteration, so the UI can replay convergence."""

    values: dict[str, float]
    r_squared: float


class DivergenceHypothesis(BaseModel):
    corrections: list[ValueCorrection]
    r_squared: float
    nrmse: float
    reproduces_figure: bool
    fit_history: list[FitStep] = Field(default_factory=list)


class DiagnosisReport(BaseModel):
    status: Literal["already_verified", "explained", "unresolved"]
    summary: str
    baseline: ReplicationReport | None = Field(
        default=None,
        description="Score with the published values; None when values are missing or cannot be simulated.",
    )
    best: DivergenceHypothesis | None = None
    alternatives: list[DivergenceHypothesis] = Field(
        default_factory=list, description="Other corrections that fit the figure about equally well."
    )
    corrected: ReplicationReport | None = None
