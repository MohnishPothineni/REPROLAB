"""Axis calibration: read tick marks and labels, then fit the pixel-to-data mapping."""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

from reprolab.digitizer.images import DigitizationError, dark_mask, find_runs
from reprolab.digitizer.text import TextBox, ends_with_superscript, find_words, read_text
from reprolab.schemas import AxisCalibration, AxisScale, PlotFrame

AxisName = Literal["x", "y"]

_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_POWER_OF_TEN_RE = re.compile(r"10(-?\d{1,2})")
_MULTIPLIER_RE = re.compile(r"(?:1[eE]|[x×]10\^?)\+?(-?\d{1,2})")
_LABEL_DEPTH_FRACTION = 0.2  # How far beyond the axis to look for tick labels.
_MAX_TICK_THICKNESS = 8
_TICK_PROBE_OFFSETS = (2, 3)  # Rows just past the axis line that a tick mark must cross.
_MAX_TICK_LENGTH = 25
_MIN_LABELS = 2


@dataclass(frozen=True)
class TickLabel:
    pixel: float
    text: str
    is_power: bool = False  # Printed with a superscript, which OCR flattens: 10² is read as "102".


@dataclass(frozen=True)
class _LineFit:
    slope: float
    intercept: float
    inliers: int


def calibrate_from_bounds(
    frame: PlotFrame, axis: AxisName, bounds: tuple[float, float], scale: AxisScale = "linear"
) -> AxisCalibration:
    """Calibrate an axis from the user-supplied values at the frame edges."""
    if bounds[0] == bounds[1]:
        raise DigitizationError(f"The {axis}-axis bounds must differ.")
    if scale == "log" and min(bounds) <= 0:
        raise DigitizationError(f"A log {axis}-axis needs positive bounds.")
    low_pixel, high_pixel = _frame_edges(frame, axis)
    low, high = (math.log10(b) for b in bounds) if scale == "log" else bounds
    slope = (high - low) / (high_pixel - low_pixel)
    return AxisCalibration(slope=slope, intercept=low - slope * low_pixel, scale=scale, source="manual", bounds=bounds)


def calibrate_from_ticks(image: np.ndarray, frame: PlotFrame, axis: AxisName) -> tuple[AxisCalibration, list[str]]:
    """Calibrate an axis by reading its tick labels. Returns the calibration and any warnings."""
    labels = _read_tick_labels(image, frame, axis)
    calibration, warnings = fit_calibration(labels, frame, axis)
    multiplier = _read_y_multiplier(image, frame) if axis == "y" and calibration.scale == "linear" else 1.0
    if multiplier != 1.0:
        calibration = calibration.model_copy(
            update={
                "slope": calibration.slope * multiplier,
                "intercept": calibration.intercept * multiplier,
                "bounds": tuple(bound * multiplier for bound in calibration.bounds),
            }
        )
        warnings.append(f"Applied the {multiplier:g} multiplier printed above the y axis.")
    return calibration, warnings


def fit_calibration(labels: list[TickLabel], frame: PlotFrame, axis: AxisName) -> tuple[AxisCalibration, list[str]]:
    """Fit a linear or log mapping to tick labels, ignoring misread outliers."""
    pixels, values, is_power_axis = _parse_labels(labels)
    if len(values) < _MIN_LABELS:
        raise DigitizationError(f"Could not read the {axis}-axis tick labels; supply {axis}_bounds manually.")

    low_pixel, high_pixel = _frame_edges(frame, axis)
    tolerance = max(2.5, 0.004 * abs(high_pixel - low_pixel))
    scale: AxisScale = "log" if is_power_axis else "linear"
    fit = _fit_line(pixels, np.log10(values) if is_power_axis else values, tolerance)
    if not is_power_axis and np.all(values > 0):
        log_fit = _fit_line(pixels, np.log10(values), tolerance)
        if log_fit and (fit is None or log_fit.inliers > fit.inliers):
            fit, scale = log_fit, "log"
    if fit is None or fit.inliers * 2 <= len(values):
        raise DigitizationError(f"The {axis}-axis tick labels are inconsistent; supply {axis}_bounds manually.")

    warnings = []
    if fit.inliers < len(values):
        warnings.append(f"Ignored {len(values) - fit.inliers} inconsistent {axis}-axis tick label(s).")
    if fit.inliers == _MIN_LABELS:
        warnings.append(f"The {axis} axis was calibrated from only two tick labels.")
    if scale == "log":
        warnings.append(f"The {axis} axis was read as logarithmic.")

    edges = [fit.slope * pixel + fit.intercept for pixel in (low_pixel, high_pixel)]
    bounds = tuple(10.0**edge if scale == "log" else edge for edge in edges)
    calibration = AxisCalibration(
        slope=fit.slope, intercept=fit.intercept, scale=scale, source="tick_labels", bounds=bounds
    )
    return calibration, warnings


def pixels_to_values(calibration: AxisCalibration, pixels: np.ndarray) -> np.ndarray:
    values = calibration.slope * np.asarray(pixels, dtype=float) + calibration.intercept
    return 10.0**values if calibration.scale == "log" else values


def values_to_pixels(calibration: AxisCalibration, values: np.ndarray) -> np.ndarray:
    """Invert :func:`pixels_to_values`; non-positive values on a log axis become NaN."""
    values = np.asarray(values, dtype=float)
    if calibration.scale == "log":
        values = np.log10(np.where(values > 0, values, np.nan))
    return (values - calibration.intercept) / calibration.slope


def _frame_edges(frame: PlotFrame, axis: AxisName) -> tuple[float, float]:
    """Pixels at the (low, high) end of an axis; y pixels grow downwards."""
    return (frame.left, frame.right) if axis == "x" else (frame.bottom, frame.top)


def _parse_labels(labels: list[TickLabel]) -> tuple[np.ndarray, np.ndarray, bool]:
    """Parse label text into numbers. The flag is True when the labels are powers of ten."""
    cleaned = [
        (label.pixel, re.sub(r"[−–—]", "-", label.text).replace(",", "").replace(" ", ""), label.is_power)
        for label in labels
    ]
    powers = [
        (pixel, match) for pixel, text, is_power in cleaned if is_power and (match := _POWER_OF_TEN_RE.fullmatch(text))
    ]
    if len(powers) >= _MIN_LABELS:
        exponents = np.array([float(match.group(1)) for _pixel, match in powers])
        return np.array([pixel for pixel, _match in powers]), 10.0**exponents, True
    numbers = [(pixel, float(text)) for pixel, text, _is_power in cleaned if _NUMBER_RE.fullmatch(text)]
    return np.array([pixel for pixel, _ in numbers]), np.array([value for _, value in numbers]), False


def _fit_line(pixels: np.ndarray, values: np.ndarray, tolerance: float) -> _LineFit | None:
    """Least-squares line through the largest set of labels that agree to within `tolerance` pixels."""
    best = np.zeros(len(pixels), dtype=bool)
    for i, j in itertools.combinations(range(len(pixels)), 2):
        if pixels[i] == pixels[j] or values[i] == values[j]:
            continue
        slope = (values[j] - values[i]) / (pixels[j] - pixels[i])
        predicted = pixels[i] + (values - values[i]) / slope
        inliers = np.abs(predicted - pixels) <= tolerance
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < _MIN_LABELS:
        return None
    slope, intercept = np.polyfit(pixels[best], values[best], 1)
    return _LineFit(float(slope), float(intercept), int(best.sum()))


def _read_tick_labels(image: np.ndarray, frame: PlotFrame, axis: AxisName) -> list[TickLabel]:
    ticks = _find_tick_marks(image, frame, axis)
    labels = []
    for box in _find_label_boxes(image, frame, axis):
        crop = image[box.top : box.bottom, box.left : box.right]
        text = read_text(crop)
        if text is None:
            continue
        center = box.center_x if axis == "x" else box.center_y
        nearest = min(ticks, key=lambda tick: abs(tick - center), default=center)
        # A tick mark is located more precisely than the middle of its label.
        pixel = nearest if abs(nearest - center) <= box.height / 2 else center
        labels.append(TickLabel(pixel, text, ends_with_superscript(crop)))
    return labels


def _outward_mask(image: np.ndarray, frame: PlotFrame, axis: AxisName) -> np.ndarray:
    """Dark mask oriented so that row 0 is the axis line and rows increase away from the plot."""
    mask = dark_mask(image)
    if axis == "x":
        return mask[round(frame.bottom) :, :]
    return mask[:, : round(frame.left) + 1][:, ::-1].T


def _axis_half_thickness(outward: np.ndarray) -> int:
    """Rows from the centre of the axis line to its outer edge."""
    return next((row for row, is_line in enumerate(outward.mean(axis=1) > 0.3) if not is_line), 1)


def _find_tick_marks(image: np.ndarray, frame: PlotFrame, axis: AxisName) -> list[float]:
    """Centres of tick marks that point outwards from the axis."""
    outward = _outward_mask(image, frame, axis)
    edge = _axis_half_thickness(outward)
    probes = [edge + offset for offset in _TICK_PROBE_OFFSETS if edge + offset < outward.shape[0]]
    if not probes:
        return []
    crossing = np.all(outward[probes], axis=0)
    return [(start + stop - 1) / 2 for start, stop in find_runs(crossing) if stop - start <= _MAX_TICK_THICKNESS]


def _tick_length(image: np.ndarray, frame: PlotFrame, axis: AxisName) -> int:
    """Distance from the axis centre to just beyond the tips of its outward tick marks."""
    outward = _outward_mask(image, frame, axis)
    edge = _axis_half_thickness(outward)
    lengths = []
    for tick in _find_tick_marks(image, frame, axis):
        column = outward[edge : edge + _MAX_TICK_LENGTH, round(tick)]
        lengths.append(int(np.argmin(column)) if not column.all() else _MAX_TICK_LENGTH)
    return edge + (int(np.median(lengths)) if lengths else 0) + 1


def _find_label_boxes(image: np.ndarray, frame: PlotFrame, axis: AxisName) -> list[TextBox]:
    """Words in the row (x axis) or column (y axis) of text closest to the axis."""
    height, width = image.shape[:2]
    offset = _tick_length(image, frame, axis)
    if axis == "x":
        top = round(frame.bottom) + offset
        words = find_words(image[top : top + int(height * _LABEL_DEPTH_FRACTION), :])
        if not words:
            return []
        first_row = min(words, key=lambda word: word.top)
        return [word.shifted(0, top) for word in words if word.top < first_row.bottom]

    right = max(0, round(frame.left) - offset)
    left = max(0, right - int(width * _LABEL_DEPTH_FRACTION))
    words = find_words(image[:, left:right])
    if not words:
        return []
    nearest_edge = max(word.right for word in words)
    return [word.shifted(left, 0) for word in words if nearest_edge - word.right <= word.height]


def _read_y_multiplier(image: np.ndarray, frame: PlotFrame) -> float:
    """Read a shared factor such as ``1e6`` printed above the y axis."""
    bottom = max(0, round(frame.top) - 2)
    top = max(0, bottom - int(image.shape[0] * 0.1))
    reach = 0.03 * (frame.right - frame.left)
    for word in find_words(image[top:bottom, :]):
        if abs(word.left - frame.left) > reach:
            continue
        text = read_text(image[top:bottom][word.top : word.bottom, word.left : word.right]) or ""
        if match := _MULTIPLIER_RE.fullmatch(text.replace("−", "-").replace(" ", "")):
            return 10.0 ** int(match.group(1))
    return 1.0
