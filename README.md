# ReproLab

**Closed-loop scientific paper replication engine** built for the **12 Days of AI** hackathon (*AI for People — Science*).

ReproLab extracts ODE models from research PDFs, compiles them safely with SymPy, extracts raster and vector-plot figures for digitization, simulates trajectories via SciPy, detects unit/parameter issues, and exports runnable Jupyter Notebooks and Python scripts.

## Layout

```text
.
├── backend/              # Self-contained Python package
│   ├── pyproject.toml
│   ├── .env.example
│   ├── reprolab/
│   │   ├── api.py            # FastAPI service
│   │   ├── benchmarks.py     # 4 curated ODE benchmarks + sample PDF generator
│   │   ├── cli.py            # extract / export / benchmarks / schema CLI
│   │   ├── exporter.py       # Safe SymPy-backed .ipynb (v4.5) and .py exporter
│   │   ├── pdf.py            # PyMuPDF text + raster/vector-plot figure extractor
│   │   ├── schemas.py        # Shared Pydantic v2 ModelIR & API contracts
│   │   ├── extraction/       # Offline heuristic + Gemini/Anthropic/OpenAI extractors
│   │   ├── math_compiler/    # Safe LaTeX/Unicode parser, validator, SciPy compiler
│   │   ├── digitizer/        # Figure image -> calibrated curves (OpenCV + offline tick-label OCR)
│   │   └── replication/      # ODE simulator, R²/RMSE scoring, inverse fitter, divergence debugger
│   └── tests/
└── docs/
    ├── INTEGRATION.md        # Handoff guide for Person 2 & Person 3
    └── model_ir.schema.json  # Generated Pydantic JSON Schema
```

## Quickstart

Requires **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)**.

```powershell
cd backend
uv sync --extra dev
```

*(Optional)* Copy `backend/.env.example` to `backend/.env` and set `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY`. Without a key, extraction runs offline via the heuristic backend.

```powershell
# Run tests
uv run pytest -v

# Start API server (docs at http://127.0.0.1:8000/docs)
uv run uvicorn reprolab.api:app --host 127.0.0.1 --port 8000 --reload

# CLI examples
uv run reprolab benchmarks --generate-pdfs ./sample_pdfs
uv run reprolab extract ./sample_pdfs/seir_epidemic.pdf --backend auto --out seir.json
uv run reprolab export seir.json --format ipynb --out seir_replication.ipynb
uv run reprolab export seir.json --format py --out seir_replication.py
uv run reprolab schema --out ../docs/model_ir.schema.json
```

See [`docs/INTEGRATION.md`](docs/INTEGRATION.md) for Python imports and HTTP endpoints.
