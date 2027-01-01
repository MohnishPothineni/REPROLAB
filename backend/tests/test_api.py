"""FastAPI TestClient tests covering all Person 1 endpoints and error paths."""

from __future__ import annotations

import nbformat
from fastapi.testclient import TestClient

from reprolab.api import create_app
from reprolab.benchmarks import BENCHMARK_IDS, generate_benchmark_pdf, get_benchmark_model


def _client() -> TestClient:
    return TestClient(create_app())


def test_health_and_benchmarks_endpoints() -> None:
    client = _client()
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    rb = client.get("/api/v1/benchmarks")
    assert rb.status_code == 200
    ids = [item["id"] for item in rb.json()]
    assert set(ids) == set(BENCHMARK_IDS)

    r_single = client.get("/api/v1/benchmarks/biomodels_unit_mismatch?missing_ic=true")
    assert r_single.status_code == 200
    y_var = next(sv for sv in r_single.json()["state_variables"] if sv["symbol"] == "Y")
    assert y_var["initial_value"] is None
    assert y_var["initial_value_missing"] is True

    assert client.get("/api/v1/benchmarks/does_not_exist").status_code == 404

    r_pdf = client.get("/api/v1/benchmarks/seir_epidemic/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF")


def test_extract_validate_simulate_and_export_endpoints() -> None:
    client = _client()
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
    assert r_val.status_code == 200
    assert len(r_val.json()["conservation_laws"]) == 1

    r_sim = client.post(
        "/api/v1/simulate/preview",
        json={"model_ir": model_ir, "parameter_overrides": {"beta": 0.5}, "num_points": 60},
    )
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert sim["success"] is True
    assert len(sim["t"]) == 60
    assert set(sim["series"].keys()) == {"S", "E", "I", "R"}

    r_nb = client.post("/api/v1/export/notebook", json={"model_ir": model_ir})
    assert r_nb.status_code == 200
    assert ".ipynb" in r_nb.headers["content-disposition"]
    nbformat.validate(nbformat.reads(r_nb.text, as_version=4))

    r_py = client.post("/api/v1/export/script", json={"model_ir": model_ir})
    assert r_py.status_code == 200
    assert ".py" in r_py.headers["content-disposition"]
    assert "def ode_rhs" in r_py.text


def test_error_responses() -> None:
    client = _client()
    # Empty PDF upload -> 400
    r_empty = client.post(
        "/api/v1/extract/pdf",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert r_empty.status_code == 400

    # Missing initial condition -> 422 with validation details
    ir_missing = get_benchmark_model("biomodels_unit_mismatch", missing_ic=True).model_dump(mode="json")
    r_sim_err = client.post("/api/v1/simulate/preview", json={"model_ir": ir_missing})
    assert r_sim_err.status_code == 422
    assert r_sim_err.json()["detail"]["validation"]["missing_initial_conditions"] == ["Y"]

    r_nb_err = client.post("/api/v1/export/notebook", json={"model_ir": ir_missing})
    assert r_nb_err.status_code == 422
