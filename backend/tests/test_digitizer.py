"""Digitizer tests: every accuracy check compares against the function that drew the plot."""

from __future__ import annotations

import base64
from dataclasses import replace

import cv2
import numpy as np
import pytest

from reprolab.benchmarks import BENCHMARK_IDS, get_benchmark_model
from reprolab.digitizer.axes import (
    _MULTIPLIER_RE,
    TickLabel,
    calibrate_from_bounds,
    fit_calibration,
    pixels_to_values,
    values_to_pixels,
)
from reprolab.digitizer.frame import detect_plot_frame
from reprolab.digitizer.images import DigitizationError, decode_image, find_runs
from reprolab.digitizer.pipeline import digitize_figure
from reprolab.math_compiler.compiler import compile_ode_system
from reprolab.schemas import DigitizedCurve, DigitizeRequest, PlotFrame

FRAME = PlotFrame(left=100, top=50, right=500, bottom=350)
T = np.linspace(0, 50, 400)


def decay(t):
    return 80 * np.exp(-np.asarray(t) / 12)


def pulse(t):
    return 60 * np.exp(-(((np.asarray(t) - 20) / 6) ** 2)) + 5


def draw_two_curves(ax, **style) -> None:
    ax.plot(T, decay(T), label="Drug", **style)
    ax.plot(T, pulse(T), label="Tumor", **style)
    ax.legend()


def nrmse(curve: DigitizedCurve, truth) -> float:
    expected = truth(np.array(curve.x))
    return float(np.sqrt(np.mean((np.array(curve.y) - expected) ** 2)) / np.ptp(truth(T)))


# --- Image helpers ---


@pytest.mark.parametrize("payload", ["not base64!", "aGVsbG8="])
def test_decode_rejects_bad_payloads(payload: str) -> None:
    with pytest.raises(DigitizationError):
        decode_image(payload)


def test_decode_accepts_plain_base64_and_data_urls() -> None:
    _ok, png = cv2.imencode(".png", np.zeros((4, 6, 3), dtype=np.uint8))
    encoded = base64.b64encode(png.tobytes()).decode()
    assert decode_image(encoded).shape == (4, 6, 3)
    assert decode_image(f"data:image/png;base64,{encoded}").shape == (4, 6, 3)


def test_find_runs_includes_runs_touching_both_ends() -> None:
    assert find_runs(np.array([1, 1, 0, 1, 0, 0, 1], dtype=bool)) == [(0, 2), (3, 4), (6, 7)]
    assert find_runs(np.zeros(3, dtype=bool)) == []


# --- Frame detection ---


def blank_image() -> np.ndarray:
    return np.full((400, 600, 3), 255, dtype=np.uint8)


def test_frame_is_found_for_boxed_and_open_axes() -> None:
    boxed = blank_image()
    cv2.rectangle(boxed, (100, 50), (500, 350), (0, 0, 0), 1)
    open_axes = blank_image()
    cv2.line(open_axes, (100, 50), (100, 350), (0, 0, 0), 1)
    cv2.line(open_axes, (100, 350), (500, 350), (0, 0, 0), 1)
    for image in (boxed, open_axes):
        frame = detect_plot_frame(image)
        assert (frame.left, frame.top, frame.right, frame.bottom) == pytest.approx((100, 50, 500, 350), abs=1)


def test_frame_ignores_a_border_around_the_whole_image() -> None:
    image = blank_image()
    cv2.rectangle(image, (0, 0), (599, 399), (0, 0, 0), 1)
    cv2.rectangle(image, (100, 50), (500, 350), (0, 0, 0), 1)
    assert detect_plot_frame(image).left == pytest.approx(100, abs=1)


def test_frame_detection_fails_clearly_without_axes() -> None:
    with pytest.raises(DigitizationError, match="manually"):
        detect_plot_frame(blank_image())


# --- Axis calibration ---


def x_labels(texts: list[str], start: float = 100, step: float = 100) -> list[TickLabel]:
    return [TickLabel(start + step * index, text) for index, text in enumerate(texts)]


def test_manual_bounds_map_to_the_frame_edges() -> None:
    y_axis = calibrate_from_bounds(FRAME, "y", (0.0, 30.0))
    assert pixels_to_values(y_axis, np.array([350, 200, 50])) == pytest.approx([0, 15, 30])
    log_axis = calibrate_from_bounds(FRAME, "y", (1.0, 1e4), "log")
    assert pixels_to_values(log_axis, np.array([350, 200, 50])) == pytest.approx([1, 100, 1e4])


@pytest.mark.parametrize(("bounds", "scale"), [((5.0, 5.0), "linear"), ((0.0, 10.0), "log")])
def test_impossible_manual_bounds_are_rejected(bounds, scale) -> None:
    with pytest.raises(DigitizationError):
        calibrate_from_bounds(FRAME, "x", bounds, scale)


def test_pixel_mapping_round_trips_and_marks_unplottable_values() -> None:
    axis = calibrate_from_bounds(FRAME, "y", (1.0, 1e4), "log")
    pixels = np.array([60.0, 222.0, 340.0])
    assert values_to_pixels(axis, pixels_to_values(axis, pixels)) == pytest.approx(pixels)
    assert np.isnan(values_to_pixels(axis, np.array([0.0]))).all()


def test_linear_tick_labels_handle_signs_and_thousands_separators() -> None:
    calibration, warnings = fit_calibration(x_labels(["−1,000", "0", "1,000", "2,000"]), FRAME, "x")
    assert calibration.scale == "linear" and warnings == []
    assert calibration.bounds == pytest.approx((-1000, 3000))


def test_a_misread_tick_label_is_ignored_with_a_warning() -> None:
    calibration, warnings = fit_calibration(x_labels(["0", "10", "28", "30", "40"]), FRAME, "x")
    assert calibration.bounds == pytest.approx((0, 40))
    assert any("Ignored 1" in warning for warning in warnings)


@pytest.mark.parametrize(
    ("texts", "is_power"), [(["1", "10", "100", "1000"], False), (["100", "101", "102", "103"], True)]
)
def test_log_axes_are_recognized(texts: list[str], is_power: bool) -> None:
    """The second case is how OCR reads 10⁰, 10¹, 10², 10³: the superscripts are flattened."""
    labels = [replace(label, is_power=is_power) for label in x_labels(texts)]
    calibration, warnings = fit_calibration(labels, FRAME, "x")
    assert calibration.scale == "log"
    assert calibration.bounds == pytest.approx((1, 1e4))
    assert any("logarithmic" in warning for warning in warnings)


@pytest.mark.parametrize("texts", [[], ["5"], ["Jan", "Feb", "Mar"], ["3", "90", "7", "41"]])
def test_unusable_tick_labels_ask_for_manual_bounds(texts: list[str]) -> None:
    with pytest.raises(DigitizationError, match="x_bounds manually"):
        fit_calibration(x_labels(texts), FRAME, "x")


def test_multiplier_regex_ignores_plain_numbers() -> None:
    for plain in ("12", "15", "100"):
        assert _MULTIPLIER_RE.fullmatch(plain) is None
    for valid, exp in (("1e6", "6"), ("1e-6", "-6"), ("×10^6", "6"), ("x10-3", "-3")):
        m = _MULTIPLIER_RE.fullmatch(valid)
        assert m is not None and m.group(1) == exp


def test_single_spurious_superscript_falls_back_to_linear() -> None:
    labels = [
        TickLabel(100, "0", False),
        TickLabel(300, "50", False),
        TickLabel(500, "100", True),
    ]
    calibration, _warnings = fit_calibration(labels, FRAME, "x")
    assert calibration.scale == "linear"
    assert calibration.bounds == pytest.approx((0.0, 100.0))


# --- Full pipeline on rendered plots ---


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="default"),
        pytest.param({"dpi": 72}, id="low-resolution"),
        pytest.param({"dpi": 300}, id="high-resolution"),
        pytest.param({"image_format": "jpeg"}, id="jpeg"),
        pytest.param({"rc": {"xtick.direction": "in", "ytick.direction": "in"}}, id="inward-ticks"),
        pytest.param({"rc": {"axes.spines.top": False, "axes.spines.right": False}}, id="open-axes"),
        pytest.param({"rc": {"font.family": "serif"}}, id="serif-font"),
        pytest.param({"rc": {"axes.facecolor": "#ebebeb", "axes.grid": True}}, id="grey-background"),
        pytest.param({"rc": {"lines.linestyle": "--"}}, id="dashed"),
        pytest.param({"rc": {"lines.linewidth": 0.7}}, id="thin-lines"),
    ],
)
def test_curves_are_recovered_across_plot_styles(render_plot, options) -> None:
    figure = digitize_figure(DigitizeRequest(image_base64=render_plot(draw_two_curves, **options)))
    assert len(figure.curves) == 2
    for truth in (decay, pulse):
        assert min(nrmse(curve, truth) for curve in figure.curves) < 0.01


def test_legend_labels_are_attached_to_the_right_curves(render_plot) -> None:
    figure = digitize_figure(DigitizeRequest(image_base64=render_plot(draw_two_curves)))
    by_label = {curve.label: curve for curve in figure.curves}
    assert set(by_label) == {"Drug", "Tumor"}
    assert nrmse(by_label["Drug"], decay) < 0.01
    assert nrmse(by_label["Tumor"], pulse) < 0.01


def test_black_and_coloured_curves_are_separated(render_plot) -> None:
    def draw(ax) -> None:
        ax.plot(T, decay(T), "k")
        ax.plot(T, pulse(T), "r")

    figure = digitize_figure(DigitizeRequest(image_base64=render_plot(draw)))
    by_color = {curve.color_hex: curve for curve in figure.curves}
    assert set(by_color) == {"#000000", "#ff0000"}
    assert nrmse(by_color["#000000"], decay) < 0.01


def test_shared_axis_multiplier_is_applied(render_plot) -> None:
    def growth(t):
        return 1e5 + 6.4e4 * np.asarray(t)

    figure = digitize_figure(DigitizeRequest(image_base64=render_plot(lambda ax: ax.plot(T, growth(T)))))
    assert nrmse(figure.curves[0], growth) < 0.01
    assert any("multiplier" in warning for warning in figure.warnings)


def test_linear_axis_from_100_to_108_is_not_mistaken_for_powers_of_ten(render_plot) -> None:
    def draw(ax) -> None:
        ax.plot(T, 100 + decay(T) / 10)
        ax.set_yticks([100, 102, 104, 106, 108])

    figure = digitize_figure(DigitizeRequest(image_base64=render_plot(draw)))
    assert figure.y_axis.scale == "linear"
    assert np.array(figure.curves[0].y) == pytest.approx(100 + decay(figure.curves[0].x) / 10, abs=0.1)


@pytest.mark.parametrize("amplitude", [1e6, 3.0])
def test_log_plot_is_recovered(render_plot, amplitude: float) -> None:
    """The smaller amplitude produces negative exponents on the tick labels."""

    def truth(t):
        return amplitude * np.exp(-np.asarray(t) / 7)

    def draw(ax) -> None:
        ax.semilogy(T, truth(T))

    figure = digitize_figure(DigitizeRequest(image_base64=render_plot(draw)))
    curve = figure.curves[0]
    assert figure.y_axis.scale == "log"
    assert np.log10(curve.y) == pytest.approx(np.log10(truth(curve.x)), abs=0.03)


def test_manual_bounds_override_tick_labels(render_plot) -> None:
    def draw(ax) -> None:
        ax.plot(T, decay(T))
        ax.set(xlim=(0, 50), ylim=(0, 90), xticks=[], yticks=[])

    image = render_plot(draw)
    with pytest.raises(DigitizationError, match="x_bounds"):
        digitize_figure(DigitizeRequest(image_base64=image))
    figure = digitize_figure(DigitizeRequest(image_base64=image, x_bounds=(0, 50), y_bounds=(0, 90)))
    assert figure.x_axis.source == "manual"
    assert nrmse(figure.curves[0], decay) < 0.01


def test_empty_plot_and_out_of_range_frame_are_rejected(render_plot) -> None:
    image = render_plot(lambda ax: ax.set(xlim=(0, 10), ylim=(0, 10)))
    with pytest.raises(DigitizationError, match="No curves"):
        digitize_figure(DigitizeRequest(image_base64=image))
    outside = PlotFrame(left=10, top=10, right=99_999, bottom=100)
    with pytest.raises(DigitizationError, match="outside the image"):
        digitize_figure(DigitizeRequest(image_base64=image, frame=outside))


@pytest.mark.parametrize("benchmark_id", BENCHMARK_IDS)
def test_benchmark_figures_match_the_solution_that_drew_them(benchmark_figure, benchmark_id: str) -> None:
    figure = benchmark_figure(benchmark_id)
    drawn_with = {"k_deg": 0.48} if benchmark_id == "biomodels_unit_mismatch" else None
    truth = compile_ode_system(get_benchmark_model(benchmark_id)).simulate_preview(drawn_with, num_points=2000)

    assert len(figure.curves) == len(truth.series)
    for series in truth.series.values():
        errors = [
            np.sqrt(np.mean((np.interp(c.x, truth.t, series) - c.y) ** 2)) / np.ptp(series) for c in figure.curves
        ]
        assert min(errors) < 0.01
