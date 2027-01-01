"""Turn a published line plot into calibrated (x, y) curves."""

from __future__ import annotations

from reprolab.digitizer.axes import calibrate_from_bounds, calibrate_from_ticks, pixels_to_values
from reprolab.digitizer.curves import extract_curves
from reprolab.digitizer.frame import detect_plot_frame
from reprolab.digitizer.images import DigitizationError, decode_image
from reprolab.schemas import DigitizedCurve, DigitizedFigure, DigitizeRequest


def digitize_figure(request: DigitizeRequest) -> DigitizedFigure:
    """Detect the plot frame, calibrate both axes and trace each coloured curve.

    Raises DigitizationError when a stage fails; the message says which manual input would fix it.
    """
    image = decode_image(request.image_base64)
    height, width = image.shape[:2]
    frame = request.frame or detect_plot_frame(image)
    if frame.left < 0 or frame.top < 0 or frame.right >= width or frame.bottom >= height:
        raise DigitizationError("The plot frame lies outside the image.")

    warnings: list[str] = []
    calibrations = {}
    for axis, bounds, scale in (
        ("x", request.x_bounds, request.x_scale),
        ("y", request.y_bounds, request.y_scale),
    ):
        if bounds is not None:
            calibrations[axis] = calibrate_from_bounds(frame, axis, bounds, scale)
        else:
            calibrations[axis], axis_warnings = calibrate_from_ticks(image, frame, axis)
            warnings.extend(axis_warnings)

    traced = extract_curves(image, frame)
    if not traced:
        raise DigitizationError("No curves found inside the plot frame.")

    return DigitizedFigure(
        image_width=width,
        image_height=height,
        frame=frame,
        x_axis=calibrations["x"],
        y_axis=calibrations["y"],
        curves=[
            DigitizedCurve(
                curve_id=f"curve_{index}",
                color_hex=curve.color_hex,
                label=curve.label,
                x=pixels_to_values(calibrations["x"], curve.x).tolist(),
                y=pixels_to_values(calibrations["y"], curve.y).tolist(),
            )
            for index, curve in enumerate(traced, start=1)
        ],
        warnings=warnings,
    )
