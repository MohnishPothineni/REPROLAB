"""FastAPI TestClient tests covering all Person 1 endpoints and error paths."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from reprolab.api import app
from reprolab.benchmarks import BENCHMARK_IDS, generate_benchmark_pdf, get_benchmark_model

client = TestClient(app)


def test_health_and_benchmarks_endpoints() -> None:
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

    rb = client.get("/api/v1/benchmarks")
    assert rb.status_code == 200
    assert {item["id"] for item in rb.json()} == set(BENCHMARK_IDS)

    r_single = client.get("/api/v1/benchmarks/biomodels_unit_mismatch?missing_ic=true")
    assert r_single.status_code == 200
    y_var = next(sv for sv in r_single.json()["state_variables"] if sv["symbol"] == "Y")
    assert y_var["initial_value"] is None

    assert client.get("/api/v1/benchmarks/does_not_exist").status_code == 404

    r_pdf = client.get("/api/v1/benchmarks/seir_epidemic/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF")


def test_extract_validate_simulate_and_export_endpoints() -> None:
    pdf_bytes = generate_benchmark_pdf("seir_epidemic")
    r_ext = client.post(
        "/api/v1/extract/pdf",
        files={"file": ("seir.pdf", pdf_bytes, "application/pdf")},
        data={"backend": "heuristic"},
    )
    assert r_ext.status_code == 200
    data = r_ext.json()
    assert data["validation"]["is_valid"] is True
    assert data["validation"]["is_simulatable"] is True
    assert len(data["figures"]) >= 1

    model_ir = data["model_ir"]
    r_val = client.post("/api/v1/validate", json=model_ir)
    assert r_val.status_code == 200 and len(r_val.json()["conservation_laws"]) == 1

    r_sim = client.post(
        "/api/v1/simulate/preview",
        json={"model_ir": model_ir, "parameter_overrides": {"beta": 0.5}, "num_points": 60},
    )
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert sim["success"] is True and len(sim["t"]) == 60
    assert set(sim["series"].keys()) == {"S", "E", "I", "R"}

    r_nb = client.post("/api/v1/export/notebook", json={"model_ir": model_ir})
    assert r_nb.status_code == 200 and ".ipynb" in r_nb.headers["content-disposition"]
    nb = json.loads(r_nb.text)
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5

    r_py = client.post("/api/v1/export/script", json={"model_ir": model_ir})
    assert r_py.status_code == 200 and ".py" in r_py.headers["content-disposition"]
    assert "def ode_rhs" in r_py.text


def test_error_responses() -> None:
    assert client.post("/api/v1/extract/pdf", files={"file": ("empty.pdf", b"", "application/pdf")}).status_code == 400

    ir_missing = get_benchmark_model("biomodels_unit_mismatch", missing_ic=True).model_dump(mode="json")
    for path in ("/api/v1/simulate/preview", "/api/v1/export/notebook", "/api/v1/export/script"):
        resp = client.post(path, json={"model_ir": ir_missing})
        assert resp.status_code == 422
        assert resp.json()["detail"]["validation"]["missing_initial_conditions"] == ["Y"]
