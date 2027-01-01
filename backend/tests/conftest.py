"""Shared figure fixtures: plots with known ground truth, rendered the way papers render them."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable
from functools import cache
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from reprolab.benchmarks import generate_benchmark_pdf
from reprolab.digitizer.pipeline import digitize_figure
from reprolab.pdf import parse_pdf
from reprolab.schemas import DigitizedFigure, DigitizeRequest

RenderPlot = Callable[..., str]


@pytest.fixture
def render_plot() -> RenderPlot:
    """Return a function that draws on a fresh axes and returns the image as base64."""

    def render(
        draw: Callable[[Any], None], dpi: int = 150, image_format: str = "png", rc: dict[str, Any] | None = None
    ) -> str:
        with plt.rc_context(rc or {}):
            fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)
            draw(ax)
            fig.tight_layout()
            buffer = io.BytesIO()
            options = {"pil_kwargs": {"quality": 60}} if image_format == "jpeg" else {}
            fig.savefig(buffer, format=image_format, **options)
            plt.close(fig)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    return render


@cache
def _digitize_benchmark(benchmark_id: str) -> DigitizedFigure:
    figure = parse_pdf(generate_benchmark_pdf(benchmark_id)).figures[0]
    assert figure.image_base64 is not None
    return digitize_figure(DigitizeRequest(image_base64=figure.image_base64))


@pytest.fixture
def benchmark_figure() -> Callable[[str], DigitizedFigure]:
    """Return a function that digitizes a benchmark PDF's figure, caching the result per benchmark."""
    return lambda benchmark_id: _digitize_benchmark(benchmark_id).model_copy(deep=True)


@pytest.fixture
def exact_figure() -> Callable[..., DigitizedFigure]:
    """Return a function that builds a figure from exact data, so scoring can be tested without images."""

    def build(
        t: np.ndarray, curves: dict[str, np.ndarray], labels: dict[str, str] | None = None, y_scale: str = "linear"
    ) -> DigitizedFigure:
        return DigitizedFigure.model_validate(
            {
                "image_width": 120,
                "image_height": 120,
                "frame": {"left": 10, "top": 10, "right": 110, "bottom": 110},
                "x_axis": {"slope": 0.1, "intercept": -1.0, "source": "manual", "bounds": (0, 10)},
                "y_axis": {
                    "slope": -1.0,
                    "intercept": 110.0,
                    "scale": y_scale,
                    "source": "manual",
                    "bounds": (0, 100),
                },
                "curves": [
                    {
                        "curve_id": curve_id,
                        "color_hex": "#000000",
                        "label": (labels or {}).get(curve_id),
                        "x": t.tolist(),
                        "y": y.tolist(),
                    }
                    for curve_id, y in curves.items()
                ],
            }
        )

    return build
