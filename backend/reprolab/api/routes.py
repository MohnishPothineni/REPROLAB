"""API route definitions for extraction, validation, preview simulation, benchmarks, and export."""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response

from reprolab.benchmarks import generate_benchmark_pdf, get_benchmark_model, list_benchmarks
from reprolab.config import get_settings
from reprolab.exporter import export_jupyter_notebook, export_python_script
from reprolab.extraction import extract_from_pdf
from reprolab.math_compiler import ModelCompilationError, compile_ode_system, validate_model_ir
from reprolab.schemas import (
    ExtractionResponse,
    ModelIR,
    NotebookExportRequest,
    PreviewSimulationRequest,
    PreviewSimulationResponse,
    ValidationReport,
)

router = APIRouter()


def _slugify(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title.lower()).strip("_")
    return (slug[:48] or "reprolab_model")


@router.get("/health")
def health() -> dict[str, Any]:
    cfg = get_settings()
    return {
        "status": "ok",
        "service": "reprolab-backend",
        "version": "0.1.0",
        "available_llm_backends": {
            "gemini": bool(cfg.effective_gemini_key),
            "anthropic": bool(cfg.anthropic_api_key),
            "openai": bool(cfg.openai_api_key),
            "heuristic": True,
        },
    }


@router.get("/api/v1/benchmarks")
def api_list_benchmarks() -> list[dict[str, Any]]:
    return list_benchmarks()


@router.get("/api/v1/benchmarks/{benchmark_id}", response_model=ModelIR)
def api_get_benchmark(
    benchmark_id: str,
    missing_ic: bool = Query(default=False, description="Return the omitted initial-condition variant (BioModels case)."),
) -> ModelIR:
    try:
        return get_benchmark_model(benchmark_id, missing_ic=missing_ic)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/v1/benchmarks/{benchmark_id}/pdf")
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


@router.post("/api/v1/extract/pdf", response_model=ExtractionResponse)
async def api_extract_pdf(
    file: UploadFile = File(...),
    backend: str | None = Form(default=None),
    backend_query: str | None = Query(default=None, alias="backend"),
) -> ExtractionResponse:
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    chosen_backend = backend or backend_query or "auto"
    cfg = get_settings()
    try:
        return extract_from_pdf(
            pdf_bytes,
            backend=chosen_backend,
            artifacts_dir=cfg.reprolab_artifacts_dir,
            settings=cfg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/v1/validate", response_model=ValidationReport)
def api_validate(model_ir: ModelIR) -> ValidationReport:
    report, _parsed = validate_model_ir(model_ir)
    return report


@router.post("/api/v1/simulate/preview", response_model=PreviewSimulationResponse)
def api_simulate_preview(request: PreviewSimulationRequest) -> PreviewSimulationResponse:
    try:
        compiled = compile_ode_system(request.model_ir)
    except ModelCompilationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": str(exc),
                "validation": exc.report.model_dump(),
            },
        ) from exc
    return compiled.simulate_preview(
        parameter_overrides=request.parameter_overrides,
        initial_overrides=request.initial_overrides,
        num_points=request.num_points,
        method=request.method,
    )


@router.post("/api/v1/export/notebook")
def api_export_notebook(request: NotebookExportRequest) -> Response:
    try:
        nb = export_jupyter_notebook(request)
    except ModelCompilationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": str(exc),
                "validation": exc.report.model_dump(),
            },
        ) from exc
    filename = f"{_slugify(request.model_ir.paper.title)}.ipynb"
    payload = json.dumps(nb, indent=2)
    return Response(
        content=payload,
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/api/v1/export/script")
def api_export_script(request: NotebookExportRequest) -> Response:
    try:
        script = export_python_script(request)
    except ModelCompilationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": str(exc),
                "validation": exc.report.model_dump(),
            },
        ) from exc
    filename = f"{_slugify(request.model_ir.paper.title)}.py"
    return Response(
        content=script,
        media_type="text/x-python",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
