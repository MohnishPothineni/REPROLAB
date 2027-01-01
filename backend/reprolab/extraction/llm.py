"""Multimodal httpx-based LLM extractors (Gemini, Anthropic, OpenAI) with strict JSON validation."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
from pydantic import ValidationError

from reprolab.pdf.parser import ParsedPDF
from reprolab.schemas.model_ir import ExtractedFigure, ExtractionMetadata, ModelIR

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
    {"symbol": string, "name": string, "initial_value": number | null, "initial_value_missing": boolean, "unit": string | null, "description": string | null}
  ],
  "parameters": [
    {"symbol": string, "name": string, "value": number | null, "value_missing": boolean, "unit": string | null, "min_value": number | null, "max_value": number | null, "description": string | null, "source_quote": string | null}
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
- Never invent missing parameter values or initial conditions; set value=null and value_missing=true (or initial_value=null and initial_value_missing=true).
- Preserve parameter units exactly as printed (even if they conflict with time_unit)."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping markdown code fences or surrounding prose."""
    cleaned = raw_text.strip()
    # Strip ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON root must be an object.")
    return data


def _pick_figure_for_prompt(figures: list[ExtractedFigure]) -> ExtractedFigure | None:
    if not figures:
        return None
    return max(figures, key=lambda f: (1 if "1" in f.figure_id or "fig" in f.caption.lower() else 0, f.width * f.height))


def _attach_figure_media(model_ir: ModelIR, figures: list[ExtractedFigure]) -> None:
    if not figures:
        return
    selected: ExtractedFigure | None = None
    if model_ir.target_figure is not None:
        for fig in figures:
            if fig.figure_id == model_ir.target_figure.figure_id:
                selected = fig
                break
        if selected is None:
            for fig in figures:
                if model_ir.target_figure.label and model_ir.target_figure.label.lower() in fig.caption.lower():
                    selected = fig
                    break
    if selected is None:
        selected = _pick_figure_for_prompt(figures)
    if selected is not None and model_ir.target_figure is not None:
        model_ir.target_figure.image_path = selected.image_path
        model_ir.target_figure.image_base64 = selected.image_base64
        model_ir.target_figure.figure_id = selected.figure_id
        model_ir.target_figure.page_number = selected.page_number


def _build_user_prompt(parsed_pdf: ParsedPDF, max_chars: int = 24000) -> str:
    fig_summary = "\n".join(
        f"- id={f.figure_id}, page={f.page_number}, caption={f.caption!r}" for f in parsed_pdf.figures
    ) or "(none extracted)"
    return (
        f"Available extracted figures:\n{fig_summary}\n\n"
        f"Paper text:\n{parsed_pdf.full_text[:max_chars]}"
    )


def _parse_and_validate_model_ir(
    raw_text: str,
    extractor_name: str,
    model_name: str,
    figures: list[ExtractedFigure],
) -> ModelIR:
    payload = extract_json_object(raw_text)
    model_ir = ModelIR.model_validate(payload)
    model_ir.extraction_metadata = ExtractionMetadata(
        extractor=extractor_name,
        model_name=model_name,
        confidence=0.9,
        notes=[f"Extracted via {extractor_name} ({model_name})."],
    )
    _attach_figure_media(model_ir, figures)
    return model_ir


class GeminiModelExtractor:
    """Gemini multimodal REST extractor via httpx."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._client = client

    def _call_api(self, prompt: str, figure: ExtractedFigure | None) -> str:
        parts: list[dict[str, Any]] = [{"text": f"{_EXTRACTION_SYSTEM_PROMPT}\n\n{prompt}"}]
        if figure and figure.image_base64:
            parts.append({"inline_data": {"mime_type": "image/png", "data": figure.image_base64}})
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        if self._client is not None:
            resp = self._client.post(url, json=body, headers=headers, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return str(data["candidates"][0]["content"]["parts"][0]["text"])

    def extract(self, parsed_pdf: ParsedPDF) -> ModelIR:
        figure = _pick_figure_for_prompt(parsed_pdf.figures)
        prompt = _build_user_prompt(parsed_pdf)
        raw = self._call_api(prompt, figure)
        try:
            return _parse_and_validate_model_ir(raw, self.name, self.model, parsed_pdf.figures)
        except (ValueError, ValidationError) as err:
            repair_prompt = f"{prompt}\n\nPrevious JSON failed validation ({err}). Fix and return ONLY valid JSON:\n{raw[:4000]}"
            raw_retry = self._call_api(repair_prompt, figure)
            return _parse_and_validate_model_ir(raw_retry, self.name, self.model, parsed_pdf.figures)


class AnthropicModelExtractor:
    """Anthropic Claude multimodal Messages API extractor via httpx."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-5",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._client = client

    def _call_api(self, prompt: str, figure: ExtractedFigure | None) -> str:
        content: list[dict[str, Any]] = []
        if figure and figure.image_base64:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": figure.image_base64,
                    },
                }
            )
        content.append({"type": "text", "text": prompt})
        body = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": 0.0,
            "system": _EXTRACTION_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": content}],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        url = "https://api.anthropic.com/v1/messages"
        if self._client is not None:
            resp = self._client.post(url, json=body, headers=headers, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return str(data["content"][0]["text"])

    def extract(self, parsed_pdf: ParsedPDF) -> ModelIR:
        figure = _pick_figure_for_prompt(parsed_pdf.figures)
        prompt = _build_user_prompt(parsed_pdf)
        raw = self._call_api(prompt, figure)
        try:
            return _parse_and_validate_model_ir(raw, self.name, self.model, parsed_pdf.figures)
        except (ValueError, ValidationError) as err:
            repair_prompt = f"{prompt}\n\nPrevious JSON failed validation ({err}). Fix and return ONLY valid JSON:\n{raw[:4000]}"
            raw_retry = self._call_api(repair_prompt, figure)
            return _parse_and_validate_model_ir(raw_retry, self.name, self.model, parsed_pdf.figures)


class OpenAIModelExtractor:
    """OpenAI multimodal Chat Completions API extractor via httpx."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._client = client

    def _call_api(self, prompt: str, figure: ExtractedFigure | None) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if figure and figure.image_base64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{figure.image_base64}"},
                }
            )
        body = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = "https://api.openai.com/v1/chat/completions"
        if self._client is not None:
            resp = self._client.post(url, json=body, headers=headers, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])

    def extract(self, parsed_pdf: ParsedPDF) -> ModelIR:
        figure = _pick_figure_for_prompt(parsed_pdf.figures)
        prompt = _build_user_prompt(parsed_pdf)
        raw = self._call_api(prompt, figure)
        try:
            return _parse_and_validate_model_ir(raw, self.name, self.model, parsed_pdf.figures)
        except (ValueError, ValidationError) as err:
            repair_prompt = f"{prompt}\n\nPrevious JSON failed validation ({err}). Fix and return ONLY valid JSON:\n{raw[:4000]}"
            raw_retry = self._call_api(repair_prompt, figure)
            return _parse_and_validate_model_ir(raw_retry, self.name, self.model, parsed_pdf.figures)
