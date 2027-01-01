"""PyMuPDF parser extracting structured text, raster images, and vector-plot crops."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from reprolab.schemas import ExtractedFigure

_CAPTION_RE = re.compile(
    r"^\s*((?:Figure|Fig\.?)\s+(\d+[A-Za-z]?))\s*[:.\-–—]?\s*(.*)$",
    re.IGNORECASE,
)

_MIN_RASTER_WIDTH = 120
_MIN_RASTER_HEIGHT = 80
_MIN_VECTOR_WIDTH = 100.0
_MIN_VECTOR_HEIGHT = 60.0
_VECTOR_DPI = 220


@dataclass
class ParsedPDF:
    full_text: str
    figures: list[ExtractedFigure]
    title_hint: str | None = None


def _save_png(png_bytes: bytes, output_dir: Path | None, figure_id: str) -> str | None:
    if output_dir is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{figure_id}.png"
    path.write_bytes(png_bytes)
    return str(path.resolve())


def _extract_captions(page: fitz.Page) -> list[tuple[str, str, fitz.Rect]]:
    captions: list[tuple[str, str, fitz.Rect]] = []
    for block in page.get_text("blocks"):
        if len(block) < 5:
            continue
        lines = [ln.strip() for ln in str(block[4]).splitlines() if ln.strip()]
        if not lines:
            continue
        joined = " ".join(lines)
        if match := _CAPTION_RE.match(joined):
            label = re.sub(r"\s+", " ", match.group(1)).strip()
            captions.append((label, joined, fitz.Rect(block[0], block[1], block[2], block[3])))
    return captions


def _rect_distance(r1: fitz.Rect, r2: fitz.Rect) -> float:
    if r1.y1 <= r2.y0 + 20:
        return abs(r2.y0 - r1.y1) + 0.25 * abs((r1.x0 + r1.x1 - r2.x0 - r2.x1) / 2.0)
    return abs((r1.y0 + r1.y1 - r2.y0 - r2.y1) / 2.0) + 120.0


def _extract_raster_figures(
    doc: fitz.Document,
    page: fitz.Page,
    page_number: int,
    captions: list[tuple[str, str, fitz.Rect]],
    output_dir: Path | None,
    used_captions: set[int],
) -> list[ExtractedFigure]:
    results: list[ExtractedFigure] = []
    seen_rects: list[fitz.Rect] = []
    for img_idx, img_info in enumerate(page.get_images(full=True)):
        xref = img_info[0]
        rects = page.get_image_rects(xref)
        if not rects:
            continue
        try:
            pix = fitz.Pixmap(doc, xref)
            if pix.width < _MIN_RASTER_WIDTH or pix.height < _MIN_RASTER_HEIGHT:
                continue
            if pix.colorspace is not None and pix.colorspace.n not in (1, 3):
                pix = fitz.Pixmap(fitz.csRGB, pix)
            if pix.alpha:
                pix = fitz.Pixmap(pix, 0)
            png_bytes = pix.tobytes("png")
            width, height = int(pix.width), int(pix.height)
        except Exception:
            continue

        rect = rects[0]
        if any(abs(rect.x0 - sr.x0) < 4 and abs(rect.y0 - sr.y0) < 4 and abs(rect.x1 - sr.x1) < 4 for sr in seen_rects):
            continue
        seen_rects.append(rect)

        matched_idx, best_dist = None, float("inf")
        for c_idx, (_label, _cap_text, cap_rect) in enumerate(captions):
            if c_idx in used_captions:
                continue
            dist = _rect_distance(rect, cap_rect)
            if dist < best_dist and dist < 350.0:
                best_dist, matched_idx = dist, c_idx

        if matched_idx is not None:
            used_captions.add(matched_idx)
            cap_label, cap_text, _ = captions[matched_idx]
            fig_id = f"p{page_number}_{re.sub(r'[^a-z0-9]+', '_', cap_label.lower()).strip('_')}"
        else:
            cap_text, fig_id = "", f"p{page_number}_img{img_idx + 1}"

        results.append(
            ExtractedFigure(
                figure_id=fig_id,
                page_number=page_number,
                caption=cap_text,
                width=width,
                height=height,
                bbox=(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
                source_type="raster",
                image_path=_save_png(png_bytes, output_dir, fig_id),
                image_base64=base64.b64encode(png_bytes).decode("ascii"),
            )
        )
    return results


def _cluster_vector_region_above_caption(
    page: fitz.Page,
    cap_rect: fitz.Rect,
    occupied_rects: list[fitz.Rect],
    prev_caption_bottom: float,
) -> fitz.Rect | None:
    page_rect = page.rect
    search_top = max(0.0, prev_caption_bottom, cap_rect.y0 - 420.0)
    candidates: list[fitz.Rect] = []
    for d in page.get_drawings():
        r = d.get("rect")
        if r is None:
            continue
        dr = fitz.Rect(r)
        if dr.width > page_rect.width * 0.96 and dr.height > page_rect.height * 0.9:
            continue
        if (dr.width < 1.0 and dr.height < 1.0) or dr.y1 < search_top or dr.y0 > cap_rect.y0 + 4.0:
            continue
        if not any(dr.intersects(occ) for occ in occupied_rects):
            candidates.append(dr)

    if len(candidates) < 4:
        return None
    filtered = [r for r in candidates if not (r.height < 2.0 and r.width > page_rect.width * 0.75)]
    if len(filtered) < 3:
        filtered = candidates

    union = fitz.Rect(filtered[0])
    for r in filtered[1:]:
        union.include_rect(r)
    if union.width < _MIN_VECTOR_WIDTH or union.height < _MIN_VECTOR_HEIGHT:
        return None

    crop = fitz.Rect(
        max(0.0, union.x0 - 36.0),
        max(0.0, union.y0 - 20.0),
        min(page_rect.width, union.x1 + 20.0),
        min(cap_rect.y0 - 2.0, union.y1 + 18.0),
    )
    return crop if crop.width >= _MIN_VECTOR_WIDTH and crop.height >= _MIN_VECTOR_HEIGHT else None


def _extract_vector_figures(
    page: fitz.Page,
    page_number: int,
    captions: list[tuple[str, str, fitz.Rect]],
    used_captions: set[int],
    existing_rects: list[fitz.Rect],
    output_dir: Path | None,
) -> list[ExtractedFigure]:
    results: list[ExtractedFigure] = []
    prev_bottom = 0.0
    for c_idx, (label, cap_text, cap_rect) in sorted(enumerate(captions), key=lambda pair: pair[1][2].y0):
        if c_idx in used_captions:
            prev_bottom = max(prev_bottom, cap_rect.y1)
            continue
        crop_rect = _cluster_vector_region_above_caption(page, cap_rect, existing_rects, prev_bottom)
        prev_bottom = max(prev_bottom, cap_rect.y1)
        if crop_rect is None:
            continue
        pix = page.get_pixmap(clip=crop_rect, dpi=_VECTOR_DPI, alpha=False)
        if pix.width < _MIN_RASTER_WIDTH or pix.height < _MIN_RASTER_HEIGHT:
            continue
        png_bytes = pix.tobytes("png")
        fig_id = f"p{page_number}_{re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')}_vec"
        existing_rects.append(crop_rect)
        used_captions.add(c_idx)
        results.append(
            ExtractedFigure(
                figure_id=fig_id,
                page_number=page_number,
                caption=cap_text,
                width=int(pix.width),
                height=int(pix.height),
                bbox=(float(crop_rect.x0), float(crop_rect.y0), float(crop_rect.x1), float(crop_rect.y1)),
                source_type="vector_crop",
                image_path=_save_png(png_bytes, output_dir, fig_id),
                image_base64=base64.b64encode(png_bytes).decode("ascii"),
            )
        )
    return results


def _detect_title_hint(page: fitz.Page) -> str | None:
    try:
        info = page.get_text("dict")
    except Exception:
        return None
    scored = [
        (max(float(sp.get("size", 0.0)) for sp in line["spans"]), "".join(str(sp.get("text", "")) for sp in line["spans"]).strip())
        for block in info.get("blocks", [])
        if block.get("type") == 0
        for line in block.get("lines", [])
        if line.get("spans") and float(line.get("bbox", [0, 0, 0, 0])[1]) < page.rect.height * 0.45
    ]
    scored = [(sz, txt) for sz, txt in scored if len(txt) >= 4]
    if not scored:
        return None
    top_size = max(sz for sz, _ in scored)
    return " ".join(txt for sz, txt in scored if sz >= top_size - 0.5).strip() or None


def parse_pdf(pdf_bytes: bytes, output_dir: Path | None = None) -> ParsedPDF:
    """Parse PDF bytes into structured text and extracted raster/vector figures."""
    if not pdf_bytes:
        raise ValueError("PDF payload is empty.")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        figures: list[ExtractedFigure] = []
        text_chunks: list[str] = []
        title_hint: str | None = None
        for idx, page in enumerate(doc):
            page_num = idx + 1
            if page_num == 1:
                title_hint = _detect_title_hint(page)
            text_chunks.append(f"--- PAGE {page_num} ---\n{(page.get_text('text') or '').strip()}")
            captions = _extract_captions(page)
            used_captions: set[int] = set()
            raster_figs = _extract_raster_figures(doc, page, page_num, captions, output_dir, used_captions)
            occupied = [fitz.Rect(*f.bbox) for f in raster_figs]
            figures.extend(raster_figs)
            figures.extend(_extract_vector_figures(page, page_num, captions, used_captions, occupied, output_dir))
        return ParsedPDF(full_text="\n\n".join(text_chunks), figures=figures, title_hint=title_hint)
    finally:
        doc.close()
