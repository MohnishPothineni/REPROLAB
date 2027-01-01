"""End-to-end PDF -> figures -> ModelIR -> ValidationReport pipeline."""

from __future__ import annotations

import uuid
from pathlib import Path

from reprolab.config import Settings, get_settings
from reprolab.extraction.base import ModelExtractor
from reprolab.extraction.heuristic import HeuristicModelExtractor
from reprolab.extraction.llm import (
    AnthropicModelExtractor,
    GeminiModelExtractor,
    OpenAIModelExtractor,
)
from reprolab.math_compiler.validator import validate_model_ir
from reprolab.pdf.parser import parse_pdf
from reprolab.schemas.model_ir import ExtractionResponse


def _resolve_extractor(backend: str, settings: Settings) -> ModelExtractor:
    chosen = (backend or "auto").lower().strip()
    if chosen == "auto":
        chosen = settings.reprolab_llm_provider
    if chosen == "auto":
        if settings.effective_gemini_key:
            chosen = "gemini"
        elif settings.anthropic_api_key:
            chosen = "anthropic"
        elif settings.openai_api_key:
            chosen = "openai"
        else:
            chosen = "heuristic"

    if chosen == "heuristic":
        return HeuristicModelExtractor()
    if chosen == "gemini":
        if not settings.effective_gemini_key:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not configured.")
        return GeminiModelExtractor(
            api_key=settings.effective_gemini_key,
            model=settings.reprolab_gemini_model,
        )
    if chosen == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not configured.")
        return AnthropicModelExtractor(
            api_key=settings.anthropic_api_key,
            model=settings.reprolab_anthropic_model,
        )
    if chosen == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")
        return OpenAIModelExtractor(
            api_key=settings.openai_api_key,
            model=settings.reprolab_openai_model,
        )
    raise ValueError(f"Unknown extraction backend {backend!r}. Expected auto|heuristic|gemini|anthropic|openai.")


def extract_from_pdf(
    pdf_bytes: bytes,
    backend: str = "auto",
    artifacts_dir: Path | None = None,
    settings: Settings | None = None,
) -> ExtractionResponse:
    """Parse PDF bytes, extract ModelIR with selected backend, and validate symbolically."""
    cfg = settings or get_settings()
    session_id = uuid.uuid4().hex[:12]
    session_dir = (artifacts_dir / session_id) if artifacts_dir is not None else None

    parsed = parse_pdf(pdf_bytes, output_dir=session_dir)
    extractor = _resolve_extractor(backend, cfg)
    model_ir = extractor.extract(parsed)
    validation, _parsed_eqs = validate_model_ir(model_ir)

    # Populate canonical sympy string back into equations when parsed cleanly
    for eq in model_ir.equations:
        if eq.target_variable in validation.canonical_equations:
            eq.rhs_sympy = validation.canonical_equations[eq.target_variable]

    return ExtractionResponse(
        session_id=session_id,
        model_ir=model_ir,
        figures=parsed.figures,
        validation=validation,
        raw_text_preview=parsed.full_text[:1500],
    )
