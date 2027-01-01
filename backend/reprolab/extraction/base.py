"""Protocol definition for ReproLab ModelIR extractors."""

from __future__ import annotations

from typing import Protocol

from reprolab.pdf.parser import ParsedPDF
from reprolab.schemas.model_ir import ModelIR


class ModelExtractor(Protocol):
    """Extracts a structured ModelIR from a ParsedPDF."""

    name: str

    def extract(self, parsed_pdf: ParsedPDF) -> ModelIR:
        ...
