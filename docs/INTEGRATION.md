# ReproLab Integration Guide

Contracts exposed by `backend/`: extraction and compilation (Person 1), digitizing and replication (Person 2), and the HTTP API used by the frontend (Person 3).

JSON Schema: [`model_ir.schema.json`](./model_ir.schema.json)

## 1. Person 2 — Python Imports

```python
from reprolab.benchmarks import generate_benchmark_pdf, get_benchmark_model
from reprolab.extraction.pipeline import extract_from_pdf
from reprolab.math_compiler.compiler import compile_ode_system
from reprolab.math_compiler.validator import validate_model_ir
from reprolab.schemas import ExtractedFigure, ModelIR

# Extract from PDF (uses configured LLM key or offline heuristic)
resp = extract_from_pdf(pdf_bytes, backend="auto")
model_ir: ModelIR = resp.model_ir
figures: list[ExtractedFigure] = resp.figures

# Inspect missing values (represented by None) and unit mismatches before fitting
report = resp.validation
print("Missing params:", report.missing_parameters)
print("Missing ICs:", report.missing_initial_conditions)
for issue in report.issues:
    if issue.code == "UNIT_MISMATCH":
        print(issue.symbol, issue.message, issue.suggestion)

# Compile into a safe, SciPy-ready ODE callable (zero eval)
compiled = compile_ode_system(model_ir)
dydt = compiled.rhs(t=0.0, y=y0, param_overrides={"beta": 0.35})
J = compiled.jacobian(t=0.0, y=y0, param_overrides={"beta": 0.35})
sim = compiled.simulate_preview(parameter_overrides={"k_deg": 0.48}, num_points=250)
```

Note: `validate_model_ir(model_ir)` returns `(report, parsed_eqs, symbolic_jacobian)`. Missing parameter values and initial conditions are indicated strictly by `None`.

Benchmarks:
- `seir_epidemic` — 4-ODE SEIR model (`S + E + I + R = N` conservation law).
- `biomodels_unit_mismatch` — `k_deg` printed in `hour^-1` (0.02) while `time_unit` is `days` (figure uses 0.48/day). Pass `missing_ic=True` to `get_benchmark_model("biomodels_unit_mismatch", missing_ic=True)` for the omitted `Y` initial condition variant.
- `pk_two_compartment` — 2-compartment oral PK model using reserved keyword `\lambda`.
- `lotka_volterra_oscillator` — Periodic predator-prey oscillator.

Each `ExtractedFigure` includes `figure_id`, `page_number`, `caption`, `width`, `height`, `bbox`, `source_type` (`"raster"` or `"vector_crop"` at 220 DPI), `image_path`, and `image_base64`.

## 2. Digitize, Replicate, Diagnose (Person 2)

```python
from reprolab.digitizer.pipeline import digitize_figure
from reprolab.replication.divergence import diagnose_divergence
from reprolab.replication.scoring import score_replication
from reprolab.schemas import DigitizeRequest, ReplicationRequest

figure = digitize_figure(DigitizeRequest(image_base64=figures[0].image_base64))
request = ReplicationRequest(model_ir=model_ir, figure=figure)
report = score_replication(request)       # status, r_squared, nrmse, per-curve scores
diagnosis = diagnose_divergence(request)  # best correction, alternatives, fit_history
```

- **Axis bounds are frame edges.** `DigitizeRequest.x_bounds` / `y_bounds` are the values at the edges of the plot box. Do not pass `target_figure.x_bounds`: that is the data range, and most plots add padding around it. Leave both unset to read the tick labels, and use them only when the API asks for manual bounds.
- **Drawing the overlay.** `report.curves[i].overlay_pixels` is the simulated curve in pixels of the submitted image. Scale by `displayed_width / figure.image_width`.
- **Verified** means every curve has R² ≥ 0.95. The headline `r_squared` normalizes each curve by its range, and it can be negative when a model is worse than a flat line. On a log y axis, errors are measured in decades.
- **Curve matching** uses legend text first, then best fit. Override it with `curve_assignment: {"curve_1": "S"}`.
- **Animating the fit.** `best.fit_history` holds `{values, r_squared}` per optimizer step. Send each step's values to `/api/v1/replicate` as overrides to get its curve.
- **Diagnosis status** is `already_verified`, `explained` or `unresolved`. Show `alternatives` when present: they fit the figure equally well (for example `beta` and `N` in SEIR, which only appear as a ratio).

Known limits: curves are separated by colour, so same-colour curves that differ only by dash style or marker are not distinguished. Images need a light background and visible axis lines. Log axes need `10ⁿ` or plain-number labels, not `2×10⁴`. The debugger looks for missing values, unit conversions and one wrong value, not several independent wrong values.

## 3. HTTP API (Person 3)

Start server:

```powershell
cd backend
uv run uvicorn reprolab.api:app --host 127.0.0.1 --port 8000
```

OpenAPI docs: `http://127.0.0.1:8000/docs`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service status & configured LLM backend flags |
| `GET` | `/api/v1/benchmarks` | List curated benchmark summaries |
| `GET` | `/api/v1/benchmarks/{id}` | Fetch benchmark `ModelIR` (`?missing_ic=true` for BioModels variant) |
| `GET` | `/api/v1/benchmarks/{id}/pdf` | Download/display generated benchmark PDF (`application/pdf`) |
| `POST` | `/api/v1/extract/pdf` | `multipart/form-data` (`file`, optional `backend=auto\|heuristic\|gemini\|anthropic\|openai`) → `ExtractionResponse` |
| `POST` | `/api/v1/validate` | Body: `ModelIR` → `ValidationReport` |
| `POST` | `/api/v1/simulate/preview` | Body: `PreviewSimulationRequest` → `PreviewSimulationResponse` |
| `POST` | `/api/v1/digitize` | Body: `DigitizeRequest` → `DigitizedFigure` |
| `POST` | `/api/v1/replicate` | Body: `ReplicationRequest` → `ReplicationReport` |
| `POST` | `/api/v1/diagnose` | Body: `ReplicationRequest` → `DiagnosisReport` (takes up to a few seconds) |
| `POST` | `/api/v1/export/notebook` | Body: `NotebookExportRequest` → downloadable `.ipynb` (nbformat v4.5) |
| `POST` | `/api/v1/export/script` | Body: `NotebookExportRequest` → downloadable `.py` |

Errors: `400` invalid/empty PDF or bad backend; `404` unknown benchmark ID; `422` compilation/validation failure with `{"detail": {"message": "...", "validation": ValidationReport}}`, or `{"detail": {"message": "..."}}` when a figure cannot be digitized or compared.
