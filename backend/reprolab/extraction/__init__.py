"""Pluggable PDF-to-ModelIR extraction pipeline (LLM + offline heuristic fallback)."""

from reprolab.extraction.base import ModelExtractor
from reprolab.extraction.heuristic import HeuristicModelExtractor
from reprolab.extraction.llm import (
    AnthropicModelExtractor,
    GeminiModelExtractor,
    OpenAIModelExtractor,
    extract_json_object,
)
from reprolab.extraction.pipeline import extract_from_pdf

__all__ = [
    "ModelExtractor",
    "HeuristicModelExtractor",
    "GeminiModelExtractor",
    "AnthropicModelExtractor",
    "OpenAIModelExtractor",
    "extract_json_object",
    "extract_from_pdf",
]
