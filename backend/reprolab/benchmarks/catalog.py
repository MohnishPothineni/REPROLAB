"""Four curated open-domain ODE benchmarks plus realistic Matplotlib+PyMuPDF PDF generation."""

from __future__ import annotations

import io
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from reprolab.math_compiler.compiler import compile_ode_system
from reprolab.schemas.model_ir import (
    EquationSpec,
    ExtractionMetadata,
    FigureSpec,
    ModelIR,
    PaperMetadata,
    ParameterSpec,
    StateVariable,
)

BENCHMARK_IDS: tuple[str, ...] = (
    "seir_epidemic",
    "biomodels_unit_mismatch",
    "pk_two_compartment",
    "lotka_volterra_oscillator",
)


def _seir_model() -> ModelIR:
    return ModelIR(
        paper=PaperMetadata(
            title="Compartmental SEIR Dynamics of a Seasonal Respiratory Outbreak",
            authors=["A. Rivera", "K. Patel"],
            source_id="benchmark:seir-epidemic",
            domain="epidemiology",
            abstract_summary=(
                "A four-compartment Susceptible-Exposed-Infectious-Recovered (SEIR) ODE model "
                "describing an acute respiratory outbreak over 160 days in a closed population of 1,000 individuals."
            ),
        ),
        time_variable="t",
        time_unit="days",
        time_span=(0.0, 160.0),
        state_variables=[
            StateVariable(symbol="S", name="Susceptible", initial_value=990.0, unit="individuals"),
            StateVariable(symbol="E", name="Exposed", initial_value=5.0, unit="individuals"),
            StateVariable(symbol="I", name="Infectious", initial_value=5.0, unit="individuals"),
            StateVariable(symbol="R", name="Recovered", initial_value=0.0, unit="individuals"),
        ],
        parameters=[
            ParameterSpec(symbol="beta", name="Transmission rate", value=0.42, unit="1/days", min_value=0.05, max_value=1.5),
            ParameterSpec(symbol="sigma", name="Incubation rate", value=0.2, unit="1/days", min_value=0.05, max_value=1.0),
            ParameterSpec(symbol="gamma", name="Recovery rate", value=0.1, unit="1/days", min_value=0.02, max_value=0.5),
            ParameterSpec(symbol="N", name="Total population", value=1000.0, unit="individuals", min_value=100.0, max_value=10000.0),
        ],
        equations=[
            EquationSpec(target_variable="S", rhs_latex=r"-\frac{\beta S I}{N}"),
            EquationSpec(target_variable="E", rhs_latex=r"\frac{\beta S I}{N} - \sigma E"),
            EquationSpec(target_variable="I", rhs_latex=r"\sigma E - \gamma I"),
            EquationSpec(target_variable="R", rhs_latex=r"\gamma I"),
        ],
        target_figure=FigureSpec(
            figure_id="fig1",
            label="Figure 1",
            caption="Figure 1: Baseline SEIR epidemic trajectories over 160 days.",
            page_number=2,
            x_label="Time (days)",
            y_label="Individuals",
            x_bounds=(0.0, 160.0),
            plotted_variables=["S", "E", "I", "R"],
        ),
        assumptions=["Closed population with no vital dynamics (S + E + I + R = N)."],
        extraction_metadata=ExtractionMetadata(extractor="benchmark_catalog", confidence=1.0),
    )


def _biomodels_unit_mismatch_model(missing_ic: bool = False) -> ModelIR:
    return ModelIR(
        paper=PaperMetadata(
            title="Transient Receptor Activation and Degradation Kinetics (BioModels Case Study)",
            authors=["M. Chen", "L. Okafor"],
            source_id="benchmark:biomodels-unit-mismatch",
            domain="biology",
            abstract_summary=(
                "A three-species signaling cascade illustrating a realistic peer-reviewed reproducibility "
                "failure: the printed degradation rate is reported in hour^-1 while the simulation axis is days."
            ),
        ),
        time_variable="t",
        time_unit="days",
        time_span=(0.0, 10.0),
        state_variables=[
            StateVariable(symbol="X", name="Active Ligand", initial_value=100.0, unit="nM"),
            StateVariable(
                symbol="Y",
                name="Phosphorylated Receptor",
                initial_value=None if missing_ic else 0.0,
                initial_value_missing=missing_ic,
                unit="nM",
            ),
            StateVariable(symbol="Z", name="Downstream Product", initial_value=0.0, unit="nM"),
        ],
        parameters=[
            ParameterSpec(symbol="k_on", name="Activation rate", value=0.6, unit="1/days", min_value=0.05, max_value=5.0),
            ParameterSpec(
                symbol="k_deg",
                name="Receptor degradation rate (unit mismatch)",
                value=0.02,
                unit="hour^-1",
                min_value=0.001,
                max_value=2.0,
                description="Printed in hour^-1 in the manuscript table; consistent daily value is 0.48 1/days.",
            ),
            ParameterSpec(symbol="k_out", name="Product formation rate", value=0.4, unit="1/days", min_value=0.05, max_value=3.0),
        ],
        equations=[
            EquationSpec(target_variable="X", rhs_latex=r"-k_{on} X"),
            EquationSpec(target_variable="Y", rhs_latex=r"k_{on} X - k_{deg} Y - k_{out} Y"),
            EquationSpec(target_variable="Z", rhs_latex=r"k_{out} Y"),
        ],
        target_figure=FigureSpec(
            figure_id="fig1",
            label="Figure 1",
            caption="Figure 1: Signaling cascade time-course simulation over 10 days (true unit-consistent k_deg = 0.48/day).",
            page_number=2,
            x_label="Time (days)",
            y_label="Concentration (nM)",
            x_bounds=(0.0, 10.0),
            plotted_variables=["X", "Y", "Z"],
        ),
        assumptions=["Demonstrates UNIT_MISMATCH detection (hour^-1 vs days) and optional missing initial condition."],
        extraction_metadata=ExtractionMetadata(
            extractor="benchmark_catalog",
            confidence=1.0,
            notes=["Intentional unit mismatch: k_deg reported in hour^-1 (0.02) while time_unit is days (0.48/day)."],
        ),
    )


def _pk_two_compartment_model() -> ModelIR:
    return ModelIR(
        paper=PaperMetadata(
            title="Two-Compartment Oral Pharmacokinetics with First-Order Elimination",
            authors=["S. Nair", "D. Brooks"],
            source_id="benchmark:pk-two-compartment",
            domain="pharmacokinetics",
            abstract_summary=(
                "A three-state oral absorption and two-compartment distribution model tracking drug amount in the gut "
                "and concentrations in central and peripheral compartments, using elimination rate lambda."
            ),
        ),
        time_variable="t",
        time_unit="hours",
        time_span=(0.0, 24.0),
        state_variables=[
            StateVariable(symbol="A_gut", name="Gut depot amount", initial_value=100.0, unit="mg"),
            StateVariable(symbol="C_central", name="Central compartment", initial_value=0.0, unit="mg/L"),
            StateVariable(symbol="C_periph", name="Peripheral compartment", initial_value=0.0, unit="mg/L"),
        ],
        parameters=[
            ParameterSpec(symbol="k_a", name="Absorption rate", value=0.8, unit="1/hours", min_value=0.1, max_value=3.0),
            ParameterSpec(symbol="lambda", name="Elimination rate", value=0.25, unit="1/hours", min_value=0.02, max_value=1.0),
            ParameterSpec(symbol="k_12", name="Central-to-peripheral rate", value=0.35, unit="1/hours", min_value=0.01, max_value=2.0),
            ParameterSpec(symbol="k_21", name="Peripheral-to-central rate", value=0.15, unit="1/hours", min_value=0.01, max_value=2.0),
        ],
        equations=[
            EquationSpec(target_variable="A_gut", rhs_latex=r"-k_{a} A_{gut}"),
            EquationSpec(target_variable="C_central", rhs_latex=r"k_{a} A_{gut} - (\lambda + k_{12}) C_{central} + k_{21} C_{periph}"),
            EquationSpec(target_variable="C_periph", rhs_latex=r"k_{12} C_{central} - k_{21} C_{periph}"),
        ],
        target_figure=FigureSpec(
            figure_id="fig1",
            label="Figure 1",
            caption="Figure 1: Two-compartment pharmacokinetic concentration profiles over 24 hours.",
            page_number=2,
            x_label="Time (hours)",
            y_label="Amount / Concentration",
            x_bounds=(0.0, 24.0),
            plotted_variables=["A_gut", "C_central", "C_periph"],
        ),
        assumptions=["Normalized compartment volume V=1 L; exercises Python reserved keyword 'lambda'."],
        extraction_metadata=ExtractionMetadata(extractor="benchmark_catalog", confidence=1.0),
    )


def _lotka_volterra_model() -> ModelIR:
    return ModelIR(
        paper=PaperMetadata(
            title="Periodic Predator-Prey Oscillations in a Lotka-Volterra Ecosystem",
            authors=["E. Kowalski", "T. Gomez"],
            source_id="benchmark:lotka-volterra",
            domain="ecology",
            abstract_summary=(
                "The classic nonlinear Lotka-Volterra two-species system producing sharp coupled periodic peaks "
                "for cross-domain verification beyond epidemiology and biology."
            ),
        ),
        time_variable="t",
        time_unit="years",
        time_span=(0.0, 20.0),
        state_variables=[
            StateVariable(symbol="Prey", name="Prey population", initial_value=40.0, unit="count"),
            StateVariable(symbol="Predator", name="Predator population", initial_value=9.0, unit="count"),
        ],
        parameters=[
            ParameterSpec(symbol="alpha", name="Prey growth rate", value=1.1, unit="1/years", min_value=0.1, max_value=3.0),
            ParameterSpec(symbol="beta", name="Predation rate", value=0.04, unit="1/years", min_value=0.005, max_value=0.2),
            ParameterSpec(symbol="delta", name="Predator growth efficiency", value=0.02, unit="1/years", min_value=0.005, max_value=0.2),
            ParameterSpec(symbol="gamma", name="Predator mortality rate", value=0.6, unit="1/years", min_value=0.1, max_value=2.0),
        ],
        equations=[
            EquationSpec(target_variable="Prey", rhs_latex=r"\alpha \cdot Prey - \beta \cdot Prey \cdot Predator"),
            EquationSpec(target_variable="Predator", rhs_latex=r"\delta \cdot Prey \cdot Predator - \gamma \cdot Predator"),
        ],
        target_figure=FigureSpec(
            figure_id="fig1",
            label="Figure 1",
            caption="Figure 1: Coupled Lotka-Volterra predator-prey oscillatory dynamics over 20 years.",
            page_number=2,
            x_label="Time (years)",
            y_label="Population",
            x_bounds=(0.0, 20.0),
            plotted_variables=["Prey", "Predator"],
        ),
        assumptions=["Unbounded prey carrying capacity; constant interaction coefficients."],
        extraction_metadata=ExtractionMetadata(extractor="benchmark_catalog", confidence=1.0),
    )


def get_benchmark_model(benchmark_id: str, missing_ic: bool = False) -> ModelIR:
    """Return a fresh ModelIR instance for one of the 4 curated benchmark IDs."""
    if benchmark_id == "seir_epidemic":
        return _seir_model()
    if benchmark_id == "biomodels_unit_mismatch":
        return _biomodels_unit_mismatch_model(missing_ic=missing_ic)
    if benchmark_id == "pk_two_compartment":
        return _pk_two_compartment_model()
    if benchmark_id == "lotka_volterra_oscillator":
        return _lotka_volterra_model()
    raise KeyError(f"Unknown benchmark_id {benchmark_id!r}. Valid IDs: {', '.join(BENCHMARK_IDS)}")


def list_benchmarks() -> list[dict[str, Any]]:
    """Return concise metadata for all curated benchmarks."""
    items: list[dict[str, Any]] = []
    for bid in BENCHMARK_IDS:
        ir = get_benchmark_model(bid)
        items.append(
            {
                "id": bid,
                "title": ir.paper.title,
                "domain": ir.paper.domain,
                "time_unit": ir.time_unit,
                "time_span": list(ir.time_span),
                "state_variables": [sv.symbol for sv in ir.state_variables],
                "parameter_count": len(ir.parameters),
                "summary": ir.paper.abstract_summary,
                "has_intentional_unit_mismatch": bid == "biomodels_unit_mismatch",
            }
        )
    return items


def _render_figure_png(benchmark_id: str, model_ir: ModelIR) -> bytes:
    """Render the ground-truth ODE simulation plot matching the manuscript figure."""
    compiled = compile_ode_system(model_ir)
    overrides: dict[str, float] | None = None
    # For the BioModels unit-mismatch benchmark, render the figure using the true daily rate
    # (0.48 1/days = 24 * 0.02 1/hours) so divergence detection can catch the 24x printed mismatch.
    if benchmark_id == "biomodels_unit_mismatch":
        overrides = {"k_deg": 0.48}

    sim = compiled.simulate_preview(parameter_overrides=overrides, num_points=300)
    if not sim.success:
        raise RuntimeError(f"Failed to simulate benchmark {benchmark_id!r}: {sim.message}")

    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=180)
    palette = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"]
    for idx, var in enumerate(compiled.state_order):
        ax.plot(sim.t, sim.series[var], color=palette[idx % len(palette)], linewidth=2.2, label=var)
    t_fig = model_ir.target_figure
    ax.set_xlabel((t_fig.x_label if t_fig and t_fig.x_label else model_ir.time_variable), fontsize=10)
    ax.set_ylabel((t_fig.y_label if t_fig and t_fig.y_label else "Value"), fontsize=10)
    ax.set_title(model_ir.paper.title, fontsize=10.5, pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    return buf.getvalue()


def generate_benchmark_pdf(benchmark_id: str) -> bytes:
    """Build a realistic 2-page research-paper PDF with equations, table, and ground-truth Figure 1."""
    ir = get_benchmark_model(benchmark_id)
    png_bytes = _render_figure_png(benchmark_id, ir)

    doc = fitz.open()
    try:
        # Page 1: Title, abstract, equations, parameters, initial conditions
        p1 = doc.new_page(width=612, height=792)
        y = 54.0

        p1.insert_textbox(fitz.Rect(54, y, 558, y + 60), ir.paper.title, fontsize=16, fontname="hebo")
        y += 58
        authors_str = ", ".join(ir.paper.authors) if ir.paper.authors else "ReproLab Benchmark Suite"
        p1.insert_text((54, y), f"{authors_str}  |  Domain: {ir.paper.domain}", fontsize=9.5, fontname="helv")
        y += 22

        p1.draw_line((54, y), (558, y), color=(0.3, 0.3, 0.3), width=0.8)
        y += 18

        p1.insert_text((54, y), "Abstract", fontsize=12, fontname="hebo")
        y += 16
        abstract = ir.paper.abstract_summary or ""
        rect = fitz.Rect(54, y, 558, y + 72)
        p1.insert_textbox(rect, abstract, fontsize=10, fontname="helv")
        y += 66

        p1.insert_text((54, y), "1. Governing ODE System", fontsize=12, fontname="hebo")
        y += 20
        for eq in ir.equations:
            p1.insert_text(
                (72, y),
                f"d{eq.target_variable}/d{ir.time_variable} = {eq.rhs_latex}",
                fontsize=10.5,
                fontname="cour",
            )
            y += 19
        y += 12

        p1.insert_text((54, y), "2. Parameters and Units", fontsize=12, fontname="hebo")
        y += 18
        p1.insert_text((62, y), "Symbol    | Value     | Unit", fontsize=9.5, fontname="cour")
        y += 14
        for p in ir.parameters:
            unit_str = p.unit or "-"
            p1.insert_text((62, y), f"{p.symbol:<9} | {p.value:<9} | {unit_str}", fontsize=9.5, fontname="cour")
            y += 15
        y += 14

        p1.insert_text((54, y), "3. Initial Conditions and Simulation Horizon", fontsize=12, fontname="hebo")
        y += 18
        for sv in ir.state_variables:
            p1.insert_text((62, y), f"{sv.symbol}(0) = {sv.initial_value}", fontsize=10, fontname="cour")
            y += 15
        y += 8
        unit_label = f" {ir.time_unit}" if ir.time_unit else ""
        p1.insert_text(
            (62, y),
            f"t in [{ir.time_span[0]:g}, {ir.time_span[1]:g}]{unit_label}",
            fontsize=10,
            fontname="cour",
        )
        y += 18
        if ir.assumptions:
            p1.insert_text((54, y), "4. Notes & Assumptions", fontsize=12, fontname="hebo")
            y += 16
            for note in ir.assumptions:
                p1.insert_textbox(fitz.Rect(62, y, 558, y + 34), f"- {note}", fontsize=9.5, fontname="helv")
                y += 28

        # Page 2: Embedded raster Figure 1 + caption
        p2 = doc.new_page(width=612, height=792)
        p2.insert_text((54, 62), "5. Numerical Simulation Results", fontsize=12, fontname="hebo")
        img_rect = fitz.Rect(54, 88, 558, 370)
        p2.insert_image(img_rect, stream=png_bytes)
        cap_text = (
            ir.target_figure.caption
            if ir.target_figure and ir.target_figure.caption
            else "Figure 1: Baseline numerical ODE simulation trajectories."
        )
        p2.insert_textbox(fitz.Rect(54, 382, 558, 430), cap_text, fontsize=9.5, fontname="helv")
        p2.insert_text(
            (54, 450),
            f"Simulated over time range t = {ir.time_span[0]:g} to {ir.time_span[1]:g}{unit_label}.",
            fontsize=9.5,
            fontname="helv",
        )

        return doc.tobytes()
    finally:
        doc.close()
