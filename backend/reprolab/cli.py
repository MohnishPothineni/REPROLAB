"""Command-line interface for ReproLab Person 1 backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import uvicorn

from reprolab.benchmarks import BENCHMARK_IDS, generate_benchmark_pdf, list_benchmarks
from reprolab.config import get_settings
from reprolab.exporter import export_jupyter_notebook, export_python_script
from reprolab.extraction import extract_from_pdf
from reprolab.math_compiler import validate_model_ir
from reprolab.schemas import ModelIR, NotebookExportRequest


def _load_model_ir(path: Path) -> ModelIR:
    raw = json.loads(path.read_text(encoding="utf-8"))
    # Accept either raw ModelIR JSON or full ExtractionResponse JSON
    if "model_ir" in raw and isinstance(raw["model_ir"], dict):
        return ModelIR.model_validate(raw["model_ir"])
    return ModelIR.model_validate(raw)


def _cmd_extract(args: argparse.Namespace) -> int:
    pdf_path = Path(args.pdf_path)
    pdf_bytes = pdf_path.read_bytes()
    cfg = get_settings()
    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else cfg.reprolab_artifacts_dir
    resp = extract_from_pdf(pdf_bytes, backend=args.backend, artifacts_dir=artifacts_dir, settings=cfg)
    payload = json.dumps(resp.model_dump(mode="json"), indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
        print(
            f"Extracted ({resp.model_ir.extraction_metadata.extractor}): "
            f"{len(resp.model_ir.equations)} ODEs, {len(resp.figures)} figure(s), "
            f"valid={resp.validation.is_valid}, simulatable={resp.validation.is_simulatable} -> {out_path}"
        )
    else:
        print(payload)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    model_ir = _load_model_ir(Path(args.model_ir_path))
    report, _parsed = validate_model_ir(model_ir)
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.is_valid else 1


def _cmd_export(args: argparse.Namespace) -> int:
    model_ir = _load_model_ir(Path(args.model_ir_path))
    req = NotebookExportRequest(
        model_ir=model_ir,
        include_counterfactual_cell=not args.no_counterfactual,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "ipynb":
        nb = export_jupyter_notebook(req)
        out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    else:
        script = export_python_script(req)
        out_path.write_text(script, encoding="utf-8")
    print(f"Exported {args.format} -> {out_path}")
    return 0


def _cmd_benchmarks(args: argparse.Namespace) -> int:
    if args.generate_pdfs:
        out_dir = Path(args.generate_pdfs)
        out_dir.mkdir(parents=True, exist_ok=True)
        for bid in BENCHMARK_IDS:
            pdf_path = out_dir / f"{bid}.pdf"
            pdf_path.write_bytes(generate_benchmark_pdf(bid))
            print(f"Generated {pdf_path}")
        return 0
    print(json.dumps(list_benchmarks(), indent=2))
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    schema = ModelIR.model_json_schema()
    payload = json.dumps(schema, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
        print(f"Wrote ModelIR JSON Schema -> {out_path}")
    else:
        print(payload)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run("reprolab.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reprolab", description="ReproLab backend CLI (Person 1)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract ModelIR and figures from a PDF paper.")
    p_ext.add_argument("pdf_path", help="Path to input PDF.")
    p_ext.add_argument("--backend", default="auto", choices=["auto", "heuristic", "gemini", "anthropic", "openai"])
    p_ext.add_argument("--out", help="Output JSON path (prints to stdout if omitted).")
    p_ext.add_argument("--artifacts-dir", help="Directory to store cropped figure PNGs.")
    p_ext.set_defaults(func=_cmd_extract)

    p_val = sub.add_parser("validate", help="Validate a ModelIR (or ExtractionResponse) JSON file.")
    p_val.add_argument("model_ir_path", help="Path to ModelIR JSON file.")
    p_val.set_defaults(func=_cmd_validate)

    p_exp = sub.add_parser("export", help="Export a ModelIR JSON file as .ipynb or .py.")
    p_exp.add_argument("model_ir_path", help="Path to ModelIR JSON file.")
    p_exp.add_argument("--format", required=True, choices=["ipynb", "py"])
    p_exp.add_argument("--out", required=True, help="Output file path.")
    p_exp.add_argument("--no-counterfactual", action="store_true", help="Omit counterfactual sensitivity cell.")
    p_exp.set_defaults(func=_cmd_export)

    p_bm = sub.add_parser("benchmarks", help="List curated benchmarks or generate sample PDFs.")
    p_bm.add_argument("--generate-pdfs", metavar="DIR", help="Write sample PDFs for all 4 benchmarks into DIR.")
    p_bm.set_defaults(func=_cmd_benchmarks)

    p_sc = sub.add_parser("schema", help="Export JSON Schema for ModelIR.")
    p_sc.add_argument("--out", help="Output JSON schema path.")
    p_sc.set_defaults(func=_cmd_schema)

    p_srv = sub.add_parser("serve", help="Run the FastAPI backend server.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    code = args.func(args)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
