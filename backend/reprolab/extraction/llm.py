"""Multimodal httpx-based LLM extractor (Gemini, Anthropic, OpenAI) with strict JSON validation."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

import httpx
from pydantic import ValidationError

from reprolab.pdf import ParsedPDF
from reprolab.schemas import ExtractedFigure, ExtractionMetadata, ModelIR

_EXTRACTION_SYSTEM_PROMPT = """You extract continuous-time ODE mathematical models from STEM research papers.
Return ONLY a single valid JSON object matching this schema (no markdown fences, no commentary):
{
  "schema_version": "1.0.0",
  "paper": {
    "title": string,
    "authors": string[],
    "source_id": string | null,
    "domain": "epidemiology" | "pharmacokinetics" | "ecology" | "physics" | "biology" | "other",
    "abstract_summary": string | null
  },
  "time_variable": "t",
  "time_unit": string | null,
  "time_span": [number, number],
  "state_variables": [
    {"symbol": string, "name": string, "initial_value": number | null, "unit": string | null, "description": string | null}
  ],
  "parameters": [
    {"symbol": string, "name": string, "value": number | null, "unit": string | null, "min_value": number | null, "max_value": number | null, "description": string | null, "source_quote": string | null}
  ],
  "equations": [
    {"target_variable": string, "rhs_latex": string, "rhs_sympy": string | null, "source_quote": string | null}
  ],
  "target_figure": {
    "figure_id": string, "label": string, "caption": string, "page_number": integer,
    "x_label": string | null, "y_label": string | null,
    "x_bounds": [number, number] | null, "y_bounds": [number, number] | null,
    "plotted_variables": string[]
  } | null,
  "assumptions": string[]
}
Rules:
- Put ONLY the right-hand side of each ODE in rhs_latex (e.g. "-beta * S * I / N", NOT "dS/dt = ...").
- Write state variables without "(t)" (e.g. "S", not "S(t)").
- Never invent missing parameter values or initial conditions; set them to null.
- Preserve parameter units exactly as printed (even if they conflict with time_unit)."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping markdown code fences or surrounding prose."""
    cleaned = raw_text.strip()
    if fence := re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE):
        cleaned = fence.group(1).strip()
    else:
        first, last = cleaned.find("{"), cleaned.rfind("}")
        if first != -1 and last > first:
            cleaned = cleaned[first : last + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON root must be an object.")
    return data


def _build_gemini(api_key: str, model: str, prompt: str, img_b64: str | None) -> tuple[str, dict[str, str], dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"text": f"{_EXTRACTION_SYSTEM_PROMPT}\n\n{prompt}"}]
    if img_b64:
        parts.append({"inline_data": {"mime_type": "image/png", "data": img_b64}})
    return (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        {"x-goog-api-key": api_key, "Content-Type": "application/json"},
        {"contents": [{"role": "user", "parts": parts}], "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}},
    )


def _build_anthropic(api_key: str, model: str, prompt: str, img_b64: str | None) -> tuple[str, dict[str, str], dict[str, Any]]:
    content: list[dict[str, Any]] = []
    if img_b64:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}})
    content.append({"type": "text", "text": prompt})
    return (
        "https://api.anthropic.com/v1/messages",
        {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
        {"model": model, "max_tokens": 4096, "temperature": 0.0, "system": _EXTRACTION_SYSTEM_PROMPT, "messages": [{"role": "user", "content": content}]},
    )


def _build_openai(api_key: str, model: str, prompt: str, img_b64: str | None) -> tuple[str, dict[str, str], dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if img_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}})
    return (
        "https://api.openai.com/v1/chat/completions",
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        {
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT}, {"role": "user", "content": content}],
        },
    )


_RequestBuilder = Callable[[str, str, str, str | None], tuple[str, dict[str, str], dict[str, Any]]]
_PROVIDERS: dict[str, tuple[str, _RequestBuilder, Callable[[dict[str, Any]], str]]] = {
    "gemini": ("gemini-3.5-flash-lite", _build_gemini, lambda d: str(d["candidates"][0]["content"]["parts"][0]["text"])),
    "anthropic": ("claude-sonnet-4-5", _build_anthropic, lambda d: str(d["content"][0]["text"])),
    "openai": ("gpt-4o", _build_openai, lambda d: str(d["choices"][0]["message"]["content"])),
}


def _pick_figure(figures: list[ExtractedFigure]) -> ExtractedFigure | None:
    if not figures:
        return None
    return max(figures, key=lambda f: (1 if "1" in f.figure_id or "fig" in f.caption.lower() else 0, f.width * f.height))


def _attach_figure_media(model_ir: ModelIR, figures: list[ExtractedFigure]) -> None:
    if not figures or model_ir.target_figure is None:
        return
    tf = model_ir.target_figure
    selected = next(
        (f for f in figures if f.figure_id == tf.figure_id),
        next((f for f in figures if tf.label and tf.label.lower() in f.caption.lower()), _pick_figure(figures)),
    )
    if selected is not None:
        tf.image_path = selected.image_path
        tf.image_base64 = selected.image_base64
        tf.figure_id = selected.figure_id
        tf.page_number = selected.page_number


def _parse_model_ir(raw_text: str, provider: str, model: str, figures: list[ExtractedFigure]) -> ModelIR:
    model_ir = ModelIR.model_validate(extract_json_object(raw_text))
    model_ir.extraction_metadata = ExtractionMetadata(
        extractor=provider,
        model_name=model,
        confidence=0.9,
        notes=[f"Extracted via {provider} ({model})."],
    )
    _attach_figure_media(model_ir, figures)
    return model_ir


def extract_via_llm(
    provider: str,
    parsed_pdf: ParsedPDF,
    api_key: str,
    model: str | None = None,
    timeout: float = 60.0,
    client: httpx.Client | None = None,
) -> ModelIR:
    """Call Gemini, Anthropic, or OpenAI with text + figure PNG, validating and retrying once on bad JSON."""
    if provider not in _PROVIDERS:
        raise ValueError(f"Unsupported LLM provider {provider!r}.")
    default_model, build_req, parse_text = _PROVIDERS[provider]
    chosen_model = model or default_model
    fig = _pick_figure(parsed_pdf.figures)
    img_b64 = fig.image_base64 if fig else None
    fig_summary = "\n".join(f"- id={f.figure_id}, page={f.page_number}, caption={f.caption!r}" for f in parsed_pdf.figures) or "(none extracted)"
    prompt = f"Available extracted figures:\n{fig_summary}\n\nPaper text:\n{parsed_pdf.full_text[:24000]}"

    def _call(user_prompt: str) -> str:
        url, headers, body = build_req(api_key, chosen_model, user_prompt, img_b64)
        if client is not None:
            resp = client.post(url, json=body, headers=headers, timeout=timeout)
        else:
            with httpx.Client(timeout=timeout) as http_client:
                resp = http_client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        return parse_text(resp.json())

    raw = _call(prompt)
    try:
        return _parse_model_ir(raw, provider, chosen_model, parsed_pdf.figures)
    except (ValueError, ValidationError) as err:
        raw_retry = _call(f"{prompt}\n\nPrevious JSON failed validation ({err}). Fix and return ONLY valid JSON:\n{raw[:4000]}")
        return _parse_model_ir(raw_retry, provider, chosen_model, parsed_pdf.figures)
