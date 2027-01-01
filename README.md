# ReproLab

**Closed-loop scientific paper replication engine** built for the **12 Days of AI** hackathon (*AI for People — Science*).

Instead of summarizing PDFs with a chatbot, ReproLab extracts differential equation (ODE) models from research papers, compiles them safely with SymPy, digitizes the paper's published figure, overlays simulated curves onto the original figure, diagnoses parameter/unit mismatches via inverse fitting, and exports runnable Jupyter Notebooks.

---

## Repository Layout

```text
.
├── backend/              # Self-contained Python package (Person 1: Extraction & Math Compiler)
│   ├── pyproject.toml
│   ├── .env.example
│   ├── reprolab/
│   │   ├── api/          # FastAPI service & routes
│   │   ├── benchmarks/   # 4 curated ODE benchmarks + sample PDF generator
│   │   ├── exporter/     # Safe SymPy-backed .ipynb and .py exporters
│   │   ├── extraction/   # Offline heuristic + multimodal LLM extractors (Gemini/Anthropic/OpenAI)
│   │   ├── math_compiler/# Safe LaTeX/Unicode parser, symbolic validator, SciPy compiler
│   │   ├── pdf/          # PyMuPDF text + raster/vector-plot figure extractor
│   │   └── schemas/      # Shared Pydantic v2 ModelIR & API contracts
│   └── tests/            # Pytest suite (security, math, PDF/LLM mocks, notebook exec, API)
└── docs/
    ├── INTEGRATION.md    # Handoff guide for Person 2 (CV/Solver) & Person 3 (Frontend)
    ├── model_ir.d.ts     # Shared TypeScript interfaces
    └── model_ir.schema.json
```

---

## Backend Quickstart (Person 1)

Requires **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)**.

```powershell
cd backend
uv sync --extra dev
```

*(Optional)* Copy `backend/.env.example` to `backend/.env` and add `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY`. Without any API key, extraction automatically runs the offline deterministic heuristic backend.

### Run Tests

```powershell
cd backend
uv run pytest -v
```

### Run the API Server

```powershell
cd backend
uv run reprolab serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation.

### CLI Usage

```powershell
cd backend

# Generate realistic sample PDFs for all 4 benchmarks
uv run reprolab benchmarks --generate-pdfs ./sample_pdfs

# Extract ModelIR + cropped figure PNGs from a PDF
uv run reprolab extract ./sample_pdfs/seir_epidemic.pdf --backend auto --out seir_extracted.json

# Validate a ModelIR (or ExtractionResponse) JSON file
uv run reprolab validate seir_extracted.json

# Export a runnable Jupyter Notebook or standalone Python script
uv run reprolab export seir_extracted.json --format ipynb --out seir_replication.ipynb
uv run reprolab export seir_extracted.json --format py --out seir_replication.py

# Regenerate JSON Schema for teammates
uv run reprolab schema --out ../docs/model_ir.schema.json
```

---

## Team Integration

See [`docs/INTEGRATION.md`](docs/INTEGRATION.md) for Python imports (Person 2), HTTP endpoint contracts (Person 3), TypeScript types ([`docs/model_ir.d.ts`](docs/model_ir.d.ts)), and JSON Schema ([`docs/model_ir.schema.json`](docs/model_ir.schema.json)).
