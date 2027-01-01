"""Curve extraction: separate lines by colour, then trace each one across the plot."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from reprolab.digitizer.images import find_runs
from reprolab.digitizer.text import find_words, read_text
from reprolab.schemas import PlotFrame

MAX_CURVES = 8

_MIN_INK = 90.0  # Distance from the background colour below which a pixel is ignored.
_MIN_NEUTRAL_INK = 200.0  # Greys must be nearly black, otherwise they are grid lines.
_NEUTRAL_ANGLE = np.deg2rad(6.0)
_SAME_COLOR_ANGLE = np.deg2rad(8.0)
_MIN_WIDTH_FRACTION = 0.25  # A curve spans at least this share of the plot.
_MAX_BRIDGE_FRACTION = 0.15  # Longest gap to bridge where a curve is dashed or hidden by another.
_FREE_JUMP_PER_COLUMN = 3.0
_FRINGE_COLOR_ANGLE = np.deg2rad(20.0)
_FRINGE_DISTANCE = 6.0
_JUMP_COST = 0.5
_MIN_VISIBLE_FRACTION = 0.3  # Dashed and partly hidden curves still show this share of their span.
_MIN_VISIBLE_THICKNESS = 0.7  # Thinner than this, relative to the line, means another curve covers it.
_SWATCH_WIDTH_FRACTION = (0.01, 0.12)


@dataclass(frozen=True)
class TracedCurve:
    """A curve in image pixel coordinates, with one y per column where it is visible."""

    color_hex: str
    label: str | None
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class _ColorLayer:
    mask: np.ndarray
    direction: np.ndarray
    color_hex: str


@dataclass(frozen=True)
class _LegendEntry:
    label: str | None  # None when the text is there but OCR cannot read it.
    rows: slice
    columns: slice


def extract_curves(image: np.ndarray, frame: PlotFrame) -> list[TracedCurve]:
    """Trace every distinctly coloured line in the plot, ordered by how much of the plot it covers."""
    plot_rows, plot_columns = _plot_interior(frame)
    plot_width = plot_columns.stop - plot_columns.start
    ink, strength = _ink_image(image, plot_rows, plot_columns)
    layers = _split_by_color(image, ink, strength, plot_rows, plot_columns)

    legend = [_find_legend_entry(image, layer.mask, plot_width) for layer in layers]
    for layer in layers:
        for entry in filter(None, legend):
            layer.mask[entry.rows, entry.columns] = False

    curves: list[TracedCurve] = []
    kept_layers: list[_ColorLayer] = []
    for layer, entry in zip(layers, legend):
        xs, ys = _trace(layer.mask[plot_rows, plot_columns], strength[plot_rows, plot_columns])
        if not _looks_like_curve(xs, plot_width):
            continue
        curve = TracedCurve(
            color_hex=layer.color_hex,
            label=entry.label if entry else None,
            x=xs + plot_columns.start,
            y=ys + plot_rows.start,
        )
        if any(_is_fringe(curve, layer, other, kept) for other, kept in zip(curves, kept_layers)):
            continue
        curves.append(curve)
        kept_layers.append(layer)
    return sorted(curves, key=lambda curve: len(curve.x), reverse=True)[:MAX_CURVES]


def _looks_like_curve(xs: np.ndarray, plot_width: int) -> bool:
    if len(xs) < 2:
        return False
    span = xs[-1] - xs[0]
    return span >= _MIN_WIDTH_FRACTION * plot_width and len(xs) >= _MIN_VISIBLE_FRACTION * span


def _is_fringe(curve: TracedCurve, layer: _ColorLayer, other: TracedCurve, other_layer: _ColorLayer) -> bool:
    """True when a curve is only the discoloured edge that JPEG compression leaves along another one."""
    if layer.direction @ other_layer.direction < np.cos(_FRINGE_COLOR_ANGLE):
        return False
    distance = np.abs(np.interp(curve.x, other.x, other.y) - curve.y)
    return bool(np.mean(distance <= _FRINGE_DISTANCE) > 0.8)


def _plot_interior(frame: PlotFrame, margin: int = 3) -> tuple[slice, slice]:
    """Rows and columns inside the frame, excluding the axis lines themselves."""
    return (
        slice(max(0, int(frame.top) + margin), int(frame.bottom) - margin + 1),
        slice(max(0, int(frame.left) + margin), int(frame.right) - margin + 1),
    )


def _ink_image(image: np.ndarray, rows: slice, columns: slice) -> tuple[np.ndarray, np.ndarray]:
    """Return the unit colour offset from the background, and its magnitude, for each pixel.

    Antialiasing blends a line with the background. That shrinks the offset but keeps its direction,
    so direction identifies a line's colour even at its soft edges.
    """
    background = np.median(image[rows, columns].reshape(-1, 3), axis=0)
    offset = background - image.astype(float)
    strength = np.linalg.norm(offset, axis=2)
    return offset / np.maximum(strength, 1e-9)[..., None], strength


def _split_by_color(
    image: np.ndarray, ink: np.ndarray, strength: np.ndarray, rows: slice, columns: slice
) -> list[_ColorLayer]:
    """Greedily peel off the most common line colour until only specks remain."""
    neutral = np.abs(ink.sum(axis=2)) / np.sqrt(3) > np.cos(_NEUTRAL_ANGLE)
    is_ink = strength > np.where(neutral, _MIN_NEUTRAL_INK, _MIN_INK)

    inside = np.zeros_like(is_ink)
    inside[rows, columns] = True
    unassigned = is_ink.copy()
    min_pixels = _MIN_WIDTH_FRACTION * (columns.stop - columns.start) / 2

    layers: list[_ColorLayer] = []
    while len(layers) < 2 * MAX_CURVES:
        directions = ink[unassigned & inside]
        if len(directions) < min_pixels:
            break
        center = _dominant_direction(directions)
        member = unassigned & (ink @ center > np.cos(_SAME_COLOR_ANGLE))
        unassigned &= ~member
        if np.count_nonzero(member & inside) >= min_pixels:
            layers.append(_ColorLayer(member, center, _solid_color(image, member & inside, strength)))
    return layers


def _dominant_direction(directions: np.ndarray) -> np.ndarray:
    bins, counts = np.unique(np.round(directions * 12).astype(int), axis=0, return_counts=True)
    center = bins[np.argmax(counts)].astype(float)
    center /= np.linalg.norm(center)
    nearby = directions[directions @ center > np.cos(_SAME_COLOR_ANGLE)]
    if len(nearby):
        center = nearby.mean(axis=0)
        center /= np.linalg.norm(center)
    return center


def _solid_color(image: np.ndarray, mask: np.ndarray, strength: np.ndarray) -> str:
    """Hex colour of the line's core, leaving out its antialiased edges."""
    core = mask & (strength >= np.percentile(strength[mask], 60))
    blue, green, red = np.median(image[core], axis=0).astype(int)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _find_legend_entry(image: np.ndarray, mask: np.ndarray, plot_width: int) -> _LegendEntry | None:
    """Find this colour's legend sample: a short, flat, isolated stroke with text to its right."""
    min_width, max_width = (fraction * plot_width for fraction in _SWATCH_WIDTH_FRACTION)
    _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    components = stats[1:].tolist()
    for component in components:
        left, top, width, height, area = component
        is_flat_stroke = min_width <= width <= max_width and height <= 0.35 * width and area >= 0.7 * width * height
        if not is_flat_stroke or any(_is_next_dash(component, other) for other in components):
            continue
        if entry := _read_legend_text(image, left, top, left + width, top + height):
            return entry
    return None


def _is_next_dash(component: list[int], other: list[int]) -> bool:
    """True when two strokes sit side by side at the same height, as in a dashed line."""
    left, top, width, height, _area = component
    other_left, other_top, other_width, other_height, _other_area = other
    gap = max(other_left - (left + width), left - (other_left + other_width))
    return 0 <= gap <= width and abs(other_top - top) <= 2 and abs(other_height - height) <= 2


def _read_legend_text(image: np.ndarray, left: int, top: int, right: int, bottom: int) -> _LegendEntry | None:
    """Read the text beside a legend sample; the sample's width sets the scale of the search."""
    width = right - left
    center = (top + bottom) // 2
    row_start = max(0, center - round(0.3 * width))
    row_stop = center + round(0.3 * width) + 1
    column_start = right + 2
    words = find_words(image[row_start:row_stop, column_start:])
    if not words or words[0].left > 0.8 * width:
        return None

    text_box = words[0]
    for word in words[1:]:
        if word.left - text_box.right > 0.5 * width:
            break
        text_box = text_box.union(word)
    box = text_box.shifted(column_start, row_start)
    return _LegendEntry(
        label=read_text(image[box.top : box.bottom, box.left : box.right]),
        rows=slice(min(top, box.top), max(bottom, box.bottom)),
        columns=slice(left, box.right),
    )


def _trace(mask: np.ndarray, strength: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Follow one line from left to right, returning its column and sub-pixel row positions.

    Each column may hold several vertical runs of the line's colour (the line plus stray marks).
    Dynamic programming picks the chain of runs that covers the most columns with the least jumping.
    """
    columns, tops, bottoms = _column_runs(mask)
    if len(columns) == 0:
        return np.array([]), np.array([])

    max_bridge = max(2, int(_MAX_BRIDGE_FRACTION * mask.shape[1]))
    scores = np.ones(len(columns))
    previous = np.full(len(columns), -1)
    for index, column in enumerate(columns):
        first = np.searchsorted(columns, column - max_bridge, side="left")
        last = np.searchsorted(columns, column, side="left")
        if first == last:
            continue
        candidates = slice(first, last)
        separation = np.maximum(tops[index] - bottoms[candidates], tops[candidates] - bottoms[index])
        allowed = _FREE_JUMP_PER_COLUMN * (column - columns[candidates])
        totals = scores[candidates] - _JUMP_COST * np.maximum(0, separation - allowed)
        best = int(np.argmax(totals))
        if totals[best] > 0:
            scores[index] += totals[best]
            previous[index] = first + best

    chain = [int(np.argmax(scores))]
    while previous[chain[-1]] >= 0:
        chain.append(int(previous[chain[-1]]))
    chain.reverse()

    rows = np.array(
        [np.average(np.arange(tops[i], bottoms[i]), weights=strength[tops[i] : bottoms[i], columns[i]]) for i in chain]
    )
    thickness = _pen_thickness(columns[chain], rows, bottoms[chain] - tops[chain])
    visible = thickness >= _MIN_VISIBLE_THICKNESS * np.median(thickness)
    # The pen's round or square cap overshoots each end of the line by half its thickness.
    cap = int(np.median(thickness)) // 2
    visible[:cap] = False
    visible[len(chain) - cap :] = False
    return columns[chain][visible].astype(float), rows[visible]


def _pen_thickness(columns: np.ndarray, rows: np.ndarray, run_heights: np.ndarray, reach: int = 3) -> np.ndarray:
    """Convert vertical run heights to line thickness, since a steep line makes tall runs."""
    indices = np.arange(len(columns))
    before = np.maximum(indices - reach, 0)
    after = np.minimum(indices + reach, len(columns) - 1)
    slopes = (rows[after] - rows[before]) / np.maximum(columns[after] - columns[before], 1)
    return run_heights / np.hypot(1.0, slopes)


def _column_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertical runs of True as parallel (column, top, bottom) arrays, ordered by column."""
    runs = [
        (column, top, bottom)
        for column in np.flatnonzero(mask.any(axis=0))
        for top, bottom in find_runs(mask[:, column])
    ]
    table = np.array(runs, dtype=int).reshape(-1, 3)
    return table[:, 0], table[:, 1], table[:, 2]
