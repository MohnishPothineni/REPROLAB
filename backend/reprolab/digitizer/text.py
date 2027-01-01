"""Text segmentation and recognition for tick labels and legends."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from rapidocr import RapidOCR

from reprolab.digitizer.images import dark_mask

_MIN_CONFIDENCE = 0.5
_PADDING = 8
_TARGET_TEXT_HEIGHT = 40
_MIN_GLYPH_HEIGHT = 5
_MAX_GAP_TO_HEIGHT = 0.45  # Characters closer than this share of the text height form one word.
_SUPERSCRIPT_RISE = 0.25

_ocr_lock = threading.Lock()


@dataclass(frozen=True)
class TextBox:
    """Half-open pixel bounds of a word."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def center_x(self) -> float:
        return (self.left + self.right - 1) / 2

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom - 1) / 2

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def shifted(self, dx: int, dy: int) -> TextBox:
        return TextBox(self.left + dx, self.top + dy, self.right + dx, self.bottom + dy)

    def union(self, other: TextBox) -> TextBox:
        return TextBox(
            min(self.left, other.left),
            min(self.top, other.top),
            max(self.right, other.right),
            max(self.bottom, other.bottom),
        )


@lru_cache(maxsize=1)
def _ocr_engine() -> RapidOCR:
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    return RapidOCR(params={"Global.log_level": "error"})


def read_text(crop: np.ndarray) -> str | None:
    """Recognize one line of text in a tight crop, or return None when unreadable."""
    if crop.size == 0:
        return None
    padded = cv2.copyMakeBorder(crop, _PADDING, _PADDING, _PADDING, _PADDING, cv2.BORDER_REPLICATE)
    zoom = max(1.0, _TARGET_TEXT_HEIGHT / crop.shape[0])
    enlarged = cv2.resize(padded, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    with _ocr_lock:
        result = _ocr_engine()(enlarged, use_det=False, use_cls=False, use_rec=True)
    if not result.txts or result.scores[0] < _MIN_CONFIDENCE:
        return None
    return result.txts[0].strip() or None


def ends_with_superscript(crop: np.ndarray) -> bool:
    """True when the last character of a word sits clearly above the baseline of the first."""
    glyphs = [glyph for glyph in _find_glyphs(crop) if glyph.height >= _MIN_GLYPH_HEIGHT]
    if len(glyphs) < 2:
        return False
    first, last = min(glyphs, key=lambda g: g.left), max(glyphs, key=lambda g: g.right)
    return first.bottom - last.bottom > _SUPERSCRIPT_RISE * first.height


def find_words(image: np.ndarray) -> list[TextBox]:
    """Group characters into words, ordered left to right."""
    glyphs = _find_glyphs(image)
    heights = [glyph.height for glyph in glyphs if glyph.height >= _MIN_GLYPH_HEIGHT]
    if not heights:
        return []
    max_gap = _MAX_GAP_TO_HEIGHT * float(np.median(heights))

    words: list[TextBox] = []
    for glyph in sorted(glyphs, key=lambda box: box.left):
        for index, word in enumerate(words):
            shares_row = glyph.top < word.bottom and word.top < glyph.bottom
            if shares_row and glyph.left - word.right <= max_gap:
                words[index] = word.union(glyph)
                break
        else:
            words.append(glyph)
    return [word for word in words if word.height >= _MIN_GLYPH_HEIGHT]


def _find_glyphs(image: np.ndarray) -> list[TextBox]:
    """Bounds of each dark connected component: a character, or a part of one."""
    mask = dark_mask(image).astype(np.uint8)
    _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [TextBox(x, y, x + w, y + h) for x, y, w, h, _area in stats[1:].tolist()]
