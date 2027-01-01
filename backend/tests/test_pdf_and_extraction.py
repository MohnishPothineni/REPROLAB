"""Tests for PDF parsing (raster + vector crops), heuristic extraction, and mocked LLM extractors."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from reprolab.benchmarks import BENCHMARK_IDS, generate_benchmark_pdf, get_benchmark_model
from reprolab.extraction import (
    AnthropicModelExtractor,
    GeminiModelExtractor,
    OpenAIModelExtractor,
    extract_from_pdf,
    extract_json_object,
)
from reprolab.math_compiler import compile_ode_system
from reprolab.pdf import parse_pdf


@pytest.mark.parametrize("benchmark_id", BENCHMARK_IDS)
def test_benchmark_pdf_roundtrip_heuristic_extraction(benchmark_id: str, tmp_path: Path) -> None:
    pdf_bytes = generate_benchmark_pdf(benchmark_id)
    assert pdf_bytes.startswith(b"%PDF")

    resp = extract_from_pdf(pdf_bytes, backend="heuristic", artifacts_dir=tmp_path)
    assert resp.model_ir.extraction_metadata.extractor == "heuristic"
    assert len(resp.figures) >= 1
    fig = resp.figures[0]
    assert fig.source_type == "raster"
    assert fig.width > 150 and fig.height > 100
    assert fig.image_base64 and len(fig.image_base64) > 100
    assert fig.image_path and Path(fig.image_path).exists()

    expected_ir = get_benchmark_model(benchmark_id)
    assert len(resp.model_ir.equations) == len(expected_ir.equations)
    assert resp.validation.is_valid
    assert resp.validation.is_simulatable

    compiled = compile_ode_system(resp.model_ir)
    sim = compiled.simulate_preview(num_points=50)
    assert sim.success
    if benchmark_id == "biomodels_unit_mismatch":
        assert any(i.code == "UNIT_MISMATCH" for i in resp.validation.issues)


def test_vector_plot_crop_fallback(tmp_path: Path) -> None:
    # Build a Matplotlib vector PDF (no raster images) and embed it into a page with a caption.
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot([0, 1, 2, 3, 4], [0, 1, 4, 2, 5], linewidth=2.0, label="Signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Value")
    ax.grid(True)
    ax.legend()
    vec_buf = io.BytesIO()
    fig.savefig(vec_buf, format="pdf")
    plt.close(fig)

    src_doc = fitz.open(stream=vec_buf.getvalue(), filetype="pdf")
    out_doc = fitz.open()
    page = out_doc.new_page(width=612, height=792)
    page.show_pdf_page(fitz.Rect(72, 90, 520, 340), src_doc, 0)
    page.insert_text((72, 360), "Figure 1: Vector-rendered trajectory curve.", fontsize=10, fontname="helv")
    pdf_bytes = out_doc.tobytes()
    src_doc.close()
    out_doc.close()

    parsed = parse_pdf(pdf_bytes, output_dir=tmp_path)
    assert len(parsed.figures) == 1
    vf = parsed.figures[0]
    assert vf.source_type == "vector_crop"
    assert vf.width > 150 and vf.height > 100
    assert "Figure 1" in vf.caption


def test_extract_json_object_with_markdown_fence() -> None:
    raw = 'Here is the extracted JSON:\n```json\n{"a": 1, "b": "ok"}\n```\nDone.'
    assert extract_json_object(raw) == {"a": 1, "b": "ok"}


def test_mocked_llm_extractors_gemini_anthropic_openai() -> None:
    seir = get_benchmark_model("seir_epidemic")
    pdf_bytes = generate_benchmark_pdf("seir_epidemic")
    parsed = parse_pdf(pdf_bytes)
    fenced_payload = "```json\n" + json.dumps(seir.model_dump(mode="json")) + "\n```"

    # Gemini (also tests repair retry on invalid first response)
    gemini_calls = {"n": 0}

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        gemini_calls["n"] += 1
        text = "not valid json {" if gemini_calls["n"] == 1 else fenced_payload
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": text}]}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(gemini_handler)) as client:
        ext = GeminiModelExtractor(api_key="test-key", client=client)
        ir = ext.extract(parsed)
    assert gemini_calls["n"] == 2
    assert ir.extraction_metadata.extractor == "gemini"
    assert ir.target_figure is not None and ir.target_figure.image_base64

    # Anthropic
    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"content": [{"type": "text", "text": fenced_payload}]})

    with httpx.Client(transport=httpx.MockTransport(anthropic_handler)) as client:
        ext_a = AnthropicModelExtractor(api_key="test-key", client=client)
        ir_a = ext_a.extract(parsed)
    assert ir_a.extraction_metadata.extractor == "anthropic"
    assert len(ir_a.equations) == 4

    # OpenAI
    def openai_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": fenced_payload}}]})

    with httpx.Client(transport=httpx.MockTransport(openai_handler)) as client:
        ext_o = OpenAIModelExtractor(api_key="test-key", client=client)
        ir_o = ext_o.extract(parsed)
    assert ir_o.extraction_metadata.extractor == "openai"
    assert len(ir_o.state_variables) == 4
