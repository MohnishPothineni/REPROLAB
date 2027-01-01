# ReproLab Integration Guide

This document defines the contract exposed by **Person 1 (`backend/`)** so **Person 2 (CV Digitizer & Inverse Fitter)** and **Person 3 (Frontend UI)** can integrate without blocking on implementation internals.

Schema files:
- JSON Schema: [`model_ir.schema.json`](./model_ir.schema.json)
- TypeScript types: [`model_ir.d.ts`](./model_ir.d.ts)

---

## 1. For Person 2 (Python CV Digitizer, Scorer & Inverse Optimizer)

Install the editable package inside `backend/` or import from `reprolab`:

```python
from reprolab.benchmarks import generate_benchmark_pdf, get_benchmark_model
from reprolab.extraction import extract_from_pdf
from reprolab.math_compiler import compile_ode_system, validate_model_ir
from reprolab.schemas import ExtractedFigure, ModelIR
```

### Typical Person 2 workflow

```python
# 1. Extract from a PDF (auto-uses LLM key if set, otherwise offline heuristic)
resp = extract_from_pdf(pdf_bytes, backend="auto")
model_ir: ModelIR = resp.model_ir
figures: list[ExtractedFigure] = resp.figures

# 2. Check missing values or unit mismatch hints BEFORE fitting
report = resp.validation
print("Missing params:", report.missing_parameters)
print("Missing ICs:", report.missing_initial_conditions)
for issue in report.issues:
    if issue.code == "UNIT_MISMATCH":
        print(issue.symbol, issue.message, issue.suggestion)

# 3. Compile into a safe, fast SciPy-ready ODE callable (zero eval!)
compiled = compile_ode_system(model_ir)
print("States:", compiled.state_order)
print("Params:", compiled.param_order)

# Evaluate RHS or analytical Jacobian with candidate parameters during least_squares
dydt = compiled.rhs(t=0.0, y=y0, param_overrides={"beta": 0.35})
J = compiled.jacobian(t=0.0, y=y0, param_overrides={"beta": 0.35})

# Or run a full trajectory preview
sim = compiled.simulate_preview(
    parameter_overrides={"k_deg": 0.48},
    initial_overrides={},
    num_points=250,
    method="auto",
)
```

### Curated benchmarks with ground-truth PDFs

- `seir_epidemic` — Clean 4-ODE SEIR replication (`S + E + I + R = N` conservation law).
- `biomodels_unit_mismatch` — Real-world `hour^-1` vs `days` unit mismatch (`k_deg = 0.02 hour^-1` printed in table; ground-truth figure rendered with `0.48 1/days`). Pass `missing_ic=True` to `get_benchmark_model("biomodels_unit_mismatch", missing_ic=True)` for the omitted initial-condition variant.
- `pk_two_compartment` — 2-compartment oral pharmacokinetics using reserved keyword `\lambda`.
- `lotka_volterra_oscillator` — Classic periodic predator-prey oscillations.

### `ExtractedFigure` payload

Each figure returned by `parse_pdf` / `extract_from_pdf` provides:
- `figure_id`: stable slug (e.g., `p2_figure_1`)
- `source_type`: `"raster"` or `"vector_crop"` (vector plots rendered at 220 DPI)
- `width`, `height`, `bbox`: image dimensions and PDF coordinates
- `image_path`: saved PNG path (when `artifacts_dir` is provided)
- `image_base64`: base64-encoded PNG ready for OpenCV decoding (`base64.b64decode`)

---

## 2. For Person 3 (Frontend UI — Next.js / Vite)

Start the backend server:

```bash
cd backend
uv run reprolab serve --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service status and configured LLM extractor availability |
| `GET` | `/api/v1/benchmarks` | List all 4 curated benchmark summaries |
| `GET` | `/api/v1/benchmarks/{id}` | Fetch benchmark `ModelIR` (`?missing_ic=true` for BioModels variant) |
| `GET` | `/api/v1/benchmarks/{id}/pdf` | Download/display generated benchmark PDF (`application/pdf`) |
| `POST` | `/api/v1/extract/pdf` | `multipart/form-data` (`file`, optional `backend=auto\|heuristic\|gemini\|anthropic\|openai`) → `ExtractionResponse` |
| `POST` | `/api/v1/validate` | Body: `ModelIR` → `ValidationReport` |
| `POST` | `/api/v1/simulate/preview` | Body: `PreviewSimulationRequest` → `PreviewSimulationResponse` (powers live What-If sliders!) |
| `POST` | `/api/v1/export/notebook` | Body: `NotebookExportRequest` → downloadable `.ipynb` |
| `POST` | `/api/v1/export/script` | Body: `NotebookExportRequest` → downloadable `.py` |

### Error semantics

- `400 Bad Request`: empty/invalid PDF or unknown extraction backend.
- `404 Not Found`: unknown `benchmark_id`.
- `422 Unprocessable Entity`: validation/compilation error on `/simulate/preview` or `/export/*`. Body includes `{ "detail": { "message": "...", "validation": ValidationReport } }` so the UI can display exact symbolic errors or missing parameters inline.
