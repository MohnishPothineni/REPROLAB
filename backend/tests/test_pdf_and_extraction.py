"""Tests for PDF parsing (raster + vector crops via PyMuPDF Pixmap), heuristic extraction, and mocked LLM extraction."""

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
from reprolab.extraction.llm import extract_json_object, extract_via_llm
from reprolab.extraction.pipeline import extract_from_pdf
from reprolab.math_compiler.compiler import compile_ode_system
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
    assert resp.validation.is_valid and resp.validation.is_simulatable

    sim = compile_ode_system(resp.model_ir).simulate_preview(num_points=50)
    assert sim.success
    if benchmark_id == "biomodels_unit_mismatch":
        assert any(i.code == "UNIT_MISMATCH" for i in resp.validation.issues)


def test_vector_plot_crop_fallback(tmp_path: Path) -> None:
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
    assert extract_json_object('Result:\n```json\n{"a": 1, "b": "ok"}\n```\nDone.') == {"a": 1, "b": "ok"}


def test_mocked_llm_providers_and_repair_retry() -> None:
    seir = get_benchmark_model("seir_epidemic")
    parsed = parse_pdf(generate_benchmark_pdf("seir_epidemic"))
    fenced = "```json\n" + json.dumps(seir.model_dump(mode="json")) + "\n```"

    gemini_calls = {"n": 0}

    def gemini_handler(_req: httpx.Request) -> httpx.Response:
        gemini_calls["n"] += 1
        text = "not valid json {" if gemini_calls["n"] == 1 else fenced
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    with httpx.Client(transport=httpx.MockTransport(gemini_handler)) as client:
        ir_g = extract_via_llm("gemini", parsed, api_key="test-key", client=client)
    assert gemini_calls["n"] == 2
    assert ir_g.extraction_metadata.extractor == "gemini"
    assert ir_g.target_figure is not None and ir_g.target_figure.image_base64

    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"content": [{"type": "text", "text": fenced}]}))
    ) as client:
        ir_a = extract_via_llm("anthropic", parsed, api_key="test-key", client=client)
    assert ir_a.extraction_metadata.extractor == "anthropic" and len(ir_a.equations) == 4

    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": fenced}}]}))
    ) as client:
        ir_o = extract_via_llm("openai", parsed, api_key="test-key", client=client)
    assert ir_o.extraction_metadata.extractor == "openai" and len(ir_o.state_variables) == 4
