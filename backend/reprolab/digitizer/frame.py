"""Plot-frame detection: find the axis lines that bound the data region."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from reprolab.digitizer.images import DigitizationError, dark_mask
from reprolab.schemas import PlotFrame

_MIN_AXIS_FRACTION = 0.35  # An axis line spans at least this share of the image.
_CORNER_TOLERANCE_FRACTION = 0.015
_MAX_LINE_THICKNESS = 12


@dataclass(frozen=True)
class _Line:
    """An axis-aligned dark line: its position across, and its extent along, its direction."""

    position: float
    start: float
    stop: float


def _find_lines(mask: np.ndarray, min_length: int) -> list[_Line]:
    """Find horizontal lines; callers transpose the mask to find vertical ones."""
    kernel = np.ones((1, min_length), dtype=np.uint8)
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    return [
        _Line(position=top + (height - 1) / 2, start=left, stop=left + width - 1)
        for left, top, width, height, _area in stats[1:].tolist()
        if height <= _MAX_LINE_THICKNESS
    ]


def detect_plot_frame(image: np.ndarray) -> PlotFrame:
    """Locate the data region from the corner where the x and y axis lines meet.

    Only the left and bottom axes are required, so open "L-shaped" plots work as well as boxed ones.
    The largest matching region wins when a figure has several panels.
    """
    height, width = image.shape[:2]
    mask = dark_mask(image)
    horizontal = _find_lines(mask, max(10, int(width * _MIN_AXIS_FRACTION)))
    vertical = _find_lines(mask.T, max(10, int(height * _MIN_AXIS_FRACTION)))
    tolerance = 3 + _CORNER_TOLERANCE_FRACTION * max(width, height)

    frames = [
        PlotFrame(left=y_axis.position, top=y_axis.start, right=x_axis.stop, bottom=x_axis.position)
        for x_axis in horizontal
        for y_axis in vertical
        if abs(x_axis.start - y_axis.position) <= tolerance and abs(y_axis.stop - x_axis.position) <= tolerance
    ]
    # An image border is also a box, but it leaves no room for tick labels.
    frames = [frame for frame in frames if frame.left > 3 and frame.bottom < height - 4]
    if not frames:
        raise DigitizationError("No plot frame found; supply the frame position manually.")
    return max(frames, key=lambda frame: (frame.right - frame.left) * (frame.bottom - frame.top))
