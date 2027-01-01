"""HTTP tests for the digitize -> replicate -> diagnose workflow."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from reprolab.api import app
from reprolab.benchmarks import generate_benchmark_pdf, get_benchmark_model

client = TestClient(app)


def test_full_loop_from_pdf_upload_to_diagnosis() -> None:
    """Uses the model as extracted from the PDF, not the curated one, so the whole chain is covered."""
    extracted = client.post(
        "/api/v1/extract/pdf",
        files={"file": ("paper.pdf", generate_benchmark_pdf("biomodels_unit_mismatch"), "application/pdf")},
        data={"backend": "heuristic"},
    ).json()

    digitized = client.post("/api/v1/digitize", json={"image_base64": extracted["figures"][0]["image_base64"]})
    assert digitized.status_code == 200
    assert len(digitized.json()["curves"]) == 3

    body = {"model_ir": extracted["model_ir"], "figure": digitized.json()}
    replicated = client.post("/api/v1/replicate", json=body)
    assert replicated.status_code == 200
    assert replicated.json()["status"] == "divergent"

    diagnosed = client.post("/api/v1/diagnose", json=body)
    assert diagnosed.status_code == 200
    correction = diagnosed.json()["best"]["corrections"][0]
    assert (correction["symbol"], correction["corrected_value"]) == ("k_deg", pytest.approx(0.48))

    body["parameter_overrides"] = {"k_deg": correction["corrected_value"]}
    assert client.post("/api/v1/replicate", json=body).json()["status"] == "verified"


def test_undigitizable_image_returns_422_with_a_message() -> None:
    response = client.post("/api/v1/digitize", json={"image_base64": "aGVsbG8="})
    assert response.status_code == 422
    assert "decoded" in response.json()["detail"]["message"]


def test_replication_errors_return_422(benchmark_figure) -> None:
    figure = benchmark_figure("biomodels_unit_mismatch").model_dump(mode="json")
    model = get_benchmark_model("biomodels_unit_mismatch", missing_ic=True).model_dump(mode="json")

    missing = client.post("/api/v1/replicate", json={"model_ir": model, "figure": figure})
    assert missing.status_code == 422
    assert "Y" in missing.json()["detail"]["message"]

    unknown = client.post(
        "/api/v1/replicate",
        json={"model_ir": model, "figure": figure, "initial_overrides": {"Y": 0.0}, "parameter_overrides": {"q": 1}},
    )
    assert unknown.status_code == 422
    assert "q" in unknown.json()["detail"]["message"]
