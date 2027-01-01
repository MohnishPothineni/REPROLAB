"""FastAPI HTTP service for the ReproLab backend."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from reprolab.benchmarks import generate_benchmark_pdf, get_benchmark_model, list_benchmarks
from reprolab.digitizer.images import DigitizationError
from reprolab.digitizer.pipeline import digitize_figure
from reprolab.exporter import export_jupyter_notebook, export_python_script
from reprolab.extraction.pipeline import available_llm_backends, extract_from_pdf
from reprolab.math_compiler.compiler import ModelCompilationError, compile_ode_system
from reprolab.math_compiler.validator import validate_model_ir
from reprolab.replication.divergence import diagnose_divergence
from reprolab.replication.observations import ReplicationError
from reprolab.replication.scoring import score_replication
from reprolab.replication.simulator import SimulationError
from reprolab.schemas import (
    DiagnosisReport,
    DigitizedFigure,
    DigitizeRequest,
    ExtractionResponse,
    ModelIR,
    NotebookExportRequest,
    PreviewSimulationRequest,
    PreviewSimulationResponse,
    ReplicationReport,
    ReplicationRequest,
    ValidationReport,
)

_DEFAULT_CORS = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000"
_cors_origins = [o.strip() for o in os.getenv("REPROLAB_CORS_ORIGINS", _DEFAULT_CORS).split(",") if o.strip()]

app = FastAPI(
    title="ReproLab Backend API",
    version="0.1.0",
    description=(
        "PDF ODE extraction, safe SymPy mathematical validation/compilation, "
        "figure digitization, replication scoring, divergence diagnosis, curated benchmarks, and Jupyter notebook export."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _slugify(title: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", title.lower()).strip("_")[:48] or "reprolab_model"


@app.exception_handler(ModelCompilationError)
async def _compilation_error_handler(_request: Request, exc: ModelCompilationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": {"message": str(exc), "validation": exc.report.model_dump()}},
    )


@app.exception_handler(DigitizationError)
@app.exception_handler(ReplicationError)
@app.exception_handler(SimulationError)
async def _replication_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": {"message": str(exc)}})


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "reprolab-backend",
        "version": "0.1.0",
        "available_llm_backends": available_llm_backends(),
    }


@app.get("/api/v1/benchmarks")
def api_list_benchmarks() -> list[dict[str, Any]]:
    return list_benchmarks()


@app.get("/api/v1/benchmarks/{benchmark_id}", response_model=ModelIR)
def api_get_benchmark(benchmark_id: str, missing_ic: bool = Query(default=False)) -> ModelIR:
    try:
        return get_benchmark_model(benchmark_id, missing_ic=missing_ic)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/benchmarks/{benchmark_id}/pdf")
def api_get_benchmark_pdf(benchmark_id: str) -> Response:
    try:
        pdf_bytes = generate_benchmark_pdf(benchmark_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{benchmark_id}.pdf"'},
    )


@app.post("/api/v1/extract/pdf", response_model=ExtractionResponse)
async def api_extract_pdf(
    file: UploadFile = File(...),
    backend: str | None = Form(default=None),
    backend_query: str | None = Query(default=None, alias="backend"),
) -> ExtractionResponse:
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    artifacts_dir = Path(os.getenv("REPROLAB_ARTIFACTS_DIR", ".reprolab_artifacts"))
    try:
        return extract_from_pdf(pdf_bytes, backend=backend or backend_query or "auto", artifacts_dir=artifacts_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/validate", response_model=ValidationReport)
def api_validate(model_ir: ModelIR) -> ValidationReport:
    report, _parsed, _jac = validate_model_ir(model_ir)
    return report


@app.post("/api/v1/simulate/preview", response_model=PreviewSimulationResponse)
def api_simulate_preview(request: PreviewSimulationRequest) -> PreviewSimulationResponse:
    return compile_ode_system(request.model_ir).simulate_preview(
        parameter_overrides=request.parameter_overrides,
        initial_overrides=request.initial_overrides,
        num_points=request.num_points,
        method=request.method,
    )


@app.post("/api/v1/digitize", response_model=DigitizedFigure)
def api_digitize(request: DigitizeRequest) -> DigitizedFigure:
    return digitize_figure(request)


@app.post("/api/v1/replicate", response_model=ReplicationReport)
def api_replicate(request: ReplicationRequest) -> ReplicationReport:
    return score_replication(request)


@app.post("/api/v1/diagnose", response_model=DiagnosisReport)
def api_diagnose(request: ReplicationRequest) -> DiagnosisReport:
    return diagnose_divergence(request)


@app.post("/api/v1/export/notebook")
def api_export_notebook(request: NotebookExportRequest) -> Response:
    nb = export_jupyter_notebook(request)
    return Response(
        content=json.dumps(nb, indent=2),
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": f'attachment; filename="{_slugify(request.model_ir.paper.title)}.ipynb"'},
    )


@app.post("/api/v1/export/script")
def api_export_script(request: NotebookExportRequest) -> Response:
    script = export_python_script(request)
    return Response(
        content=script,
        media_type="text/x-python",
        headers={"Content-Disposition": f'attachment; filename="{_slugify(request.model_ir.paper.title)}.py"'},
    )
