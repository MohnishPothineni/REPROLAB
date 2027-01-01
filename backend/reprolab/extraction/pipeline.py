"""End-to-end PDF -> figures -> ModelIR -> ValidationReport pipeline."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

from reprolab.extraction.heuristic import extract_heuristic
from reprolab.extraction.llm import extract_via_llm
from reprolab.math_compiler.validator import validate_model_ir
from reprolab.pdf import parse_pdf
from reprolab.schemas import ExtractionResponse


def _provider_key(provider: str) -> str | None:
    if provider == "gemini":
        return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
    if provider == "anthropic":
        return os.getenv("ANTHROPIC_API_KEY") or None
    if provider == "openai":
        return os.getenv("OPENAI_API_KEY") or None
    return None


def available_llm_backends() -> dict[str, bool]:
    return {
        "gemini": bool(_provider_key("gemini")),
        "anthropic": bool(_provider_key("anthropic")),
        "openai": bool(_provider_key("openai")),
        "heuristic": True,
    }


def extract_from_pdf(
    pdf_bytes: bytes,
    backend: str = "auto",
    artifacts_dir: Path | None = None,
) -> ExtractionResponse:
    """Parse PDF bytes, extract ModelIR with selected backend, and validate symbolically."""
    session_id = uuid.uuid4().hex[:12]
    session_dir = (artifacts_dir / session_id) if artifacts_dir is not None else None
    parsed = parse_pdf(pdf_bytes, output_dir=session_dir)

    chosen = (backend or "auto").lower().strip()
    if chosen == "auto":
        chosen = os.getenv("REPROLAB_LLM_PROVIDER", "auto").lower().strip()
    if chosen == "auto":
        chosen = next((p for p in ("gemini", "anthropic", "openai") if _provider_key(p)), "heuristic")

    if chosen == "heuristic":
        model_ir = extract_heuristic(parsed)
    elif chosen in ("gemini", "anthropic", "openai"):
        api_key = _provider_key(chosen)
        if not api_key:
            raise ValueError(f"API key for '{chosen}' is not configured.")
        model_ir = extract_via_llm(
            chosen,
            parsed,
            api_key=api_key,
            model=os.getenv("GEMINI_MODEL") or None if chosen == "gemini" else None,
        )
    else:
        raise ValueError(f"Unknown extraction backend {backend!r}. Expected auto|heuristic|gemini|anthropic|openai.")

    validation, _parsed_eqs, _jac = validate_model_ir(model_ir)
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
