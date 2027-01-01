"""Minimal CLI for offline extraction, export, benchmark PDFs, and JSON Schema generation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from reprolab.benchmarks import BENCHMARK_IDS, generate_benchmark_pdf, list_benchmarks
from reprolab.exporter import export_jupyter_notebook, export_python_script
from reprolab.extraction.pipeline import extract_from_pdf
from reprolab.schemas import ModelIR, NotebookExportRequest


def _load_model_ir(path: Path) -> ModelIR:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ModelIR.model_validate(raw["model_ir"] if isinstance(raw.get("model_ir"), dict) else raw)


def main() -> None:
    parser = argparse.ArgumentParser(prog="reprolab", description="ReproLab backend CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("pdf_path")
    p_ext.add_argument("--backend", default="auto", choices=["auto", "heuristic", "gemini", "anthropic", "openai"])
    p_ext.add_argument("--out")
    p_ext.add_argument("--artifacts-dir", default=os.getenv("REPROLAB_ARTIFACTS_DIR", ".reprolab_artifacts"))

    p_exp = sub.add_parser("export")
    p_exp.add_argument("model_ir_path")
    p_exp.add_argument("--format", required=True, choices=["ipynb", "py"])
    p_exp.add_argument("--out", required=True)

    p_bm = sub.add_parser("benchmarks")
    p_bm.add_argument("--generate-pdfs", metavar="DIR")

    p_sc = sub.add_parser("schema")
    p_sc.add_argument("--out")

    args = parser.parse_args()
    if args.command == "extract":
        resp = extract_from_pdf(Path(args.pdf_path).read_bytes(), backend=args.backend, artifacts_dir=Path(args.artifacts_dir))
        payload = json.dumps(resp.model_dump(mode="json"), indent=2)
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(payload, encoding="utf-8")
            print(f"Extracted ({resp.model_ir.extraction_metadata.extractor}): {len(resp.model_ir.equations)} ODEs, {len(resp.figures)} figure(s), valid={resp.validation.is_valid}, simulatable={resp.validation.is_simulatable} -> {out}")
        else:
            print(payload)
    elif args.command == "export":
        req = NotebookExportRequest(model_ir=_load_model_ir(Path(args.model_ir_path)))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(export_jupyter_notebook(req), indent=2) if args.format == "ipynb" else export_python_script(req), encoding="utf-8")
        print(f"Exported {args.format} -> {out}")
    elif args.command == "benchmarks":
        if args.generate_pdfs:
            out_dir = Path(args.generate_pdfs)
            out_dir.mkdir(parents=True, exist_ok=True)
            for bid in BENCHMARK_IDS:
                (out_dir / f"{bid}.pdf").write_bytes(generate_benchmark_pdf(bid))
                print(f"Generated {out_dir / f'{bid}.pdf'}")
        else:
            print(json.dumps(list_benchmarks(), indent=2))
    elif args.command == "schema":
        payload = json.dumps(ModelIR.model_json_schema(), indent=2)
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(payload, encoding="utf-8")
            print(f"Wrote ModelIR JSON Schema -> {out}")
        else:
            print(payload)


if __name__ == "__main__":
    main()
