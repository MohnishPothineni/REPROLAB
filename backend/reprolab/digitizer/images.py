"""Image decoding and small mask helpers shared by the digitizer stages."""

from __future__ import annotations

import base64
import binascii

import cv2
import numpy as np


class DigitizationError(ValueError):
    """Raised when a figure cannot be converted into calibrated data curves."""


def decode_image(image_base64: str) -> np.ndarray:
    """Decode a base64 string (optionally a data URL) into a BGR image."""
    payload = image_base64.split(",", 1)[1] if image_base64.startswith("data:") else image_base64
    try:
        raw = base64.b64decode(payload, validate=True)
    except binascii.Error as exc:
        raise DigitizationError("Figure image is not valid base64.") from exc
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR) if raw else None
    if image is None:
        raise DigitizationError("Figure image could not be decoded; expected a PNG or JPEG.")
    return image


def dark_mask(image: np.ndarray, threshold: int = 150) -> np.ndarray:
    """Return True where a pixel is dark enough to be an axis line, tick or text."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < threshold


def find_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open (start, stop) index ranges where a 1-D boolean array is True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    return [(int(start), int(stop)) for start, stop in zip(edges[::2], edges[1::2])]
