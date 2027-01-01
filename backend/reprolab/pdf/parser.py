"""PyMuPDF parser extracting structured page text, raster images, and vector-plot crops."""

from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from reprolab.schemas.model_ir import ExtractedFigure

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
class ParsedPage:
    page_number: int
    text: str
    width: float
    height: float
    title_candidates: list[tuple[float, str]] = field(default_factory=list)


@dataclass
class ParsedPDF:
    pages: list[ParsedPage]
    full_text: str
    figures: list[ExtractedFigure]
    title_hint: str | None = None


def _encode_png_base64(png_bytes: bytes) -> str:
    return base64.b64encode(png_bytes).decode("ascii")


def _save_png(png_bytes: bytes, output_dir: Path | None, figure_id: str) -> str | None:
    if output_dir is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{figure_id}.png"
    path.write_bytes(png_bytes)
    return str(path.resolve())


def _extract_captions(page: fitz.Page) -> list[tuple[str, str, fitz.Rect]]:
    """Return [(figure_label, full_caption_text, bbox_rect), ...] for a page."""
    captions: list[tuple[str, str, fitz.Rect]] = []
    blocks = page.get_text("blocks")
    for block in blocks:
        if len(block) < 5:
            continue
        x0, y0, x1, y1, text = block[0], block[1], block[2], block[3], str(block[4])
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue
        joined = " ".join(lines)
        match = _CAPTION_RE.match(joined)
        if match:
            label = re.sub(r"\s+", " ", match.group(1)).strip()
            captions.append((label, joined, fitz.Rect(x0, y0, x1, y1)))
    return captions


def _rect_distance(r1: fitz.Rect, r2: fitz.Rect) -> float:
    """Vertical-biased distance between a figure rect and a caption rect."""
    cy1 = (r1.y0 + r1.y1) / 2.0
    cy2 = (r2.y0 + r2.y1) / 2.0
    # Captions sit below or right beside plots; strongly prefer image above caption.
    if r1.y1 <= r2.y0 + 20:
        return abs(r2.y0 - r1.y1) + 0.25 * abs((r1.x0 + r1.x1 - r2.x0 - r2.x1) / 2.0)
    return abs(cy1 - cy2) + 120.0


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
    images = page.get_images(full=True)
    for img_idx, img_info in enumerate(images):
        xref = img_info[0]
        rects = page.get_image_rects(xref)
        if not rects:
            continue
        try:
            extracted = doc.extract_image(xref)
            raw_bytes = extracted["image"]
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                width, height = pil_img.size
                if width < _MIN_RASTER_WIDTH or height < _MIN_RASTER_HEIGHT:
                    continue
                buf = io.BytesIO()
                pil_img.convert("RGB").save(buf, format="PNG")
                png_bytes = buf.getvalue()
        except Exception:
            continue

        rect = rects[0]
        if any(abs(rect.x0 - sr.x0) < 4 and abs(rect.y0 - sr.y0) < 4 and abs(rect.x1 - sr.x1) < 4 for sr in seen_rects):
            continue
        seen_rects.append(rect)

        matched_caption_idx: int | None = None
        best_dist = float("inf")
        for c_idx, (_label, _cap_text, cap_rect) in enumerate(captions):
            if c_idx in used_captions:
                continue
            dist = _rect_distance(rect, cap_rect)
            if dist < best_dist and dist < 350.0:
                best_dist = dist
                matched_caption_idx = c_idx

        if matched_caption_idx is not None:
            used_captions.add(matched_caption_idx)
            cap_label, cap_text, _ = captions[matched_caption_idx]
            slug = re.sub(r"[^a-z0-9]+", "_", cap_label.lower()).strip("_")
            fig_id = f"p{page_number}_{slug}"
        else:
            cap_text = ""
            fig_id = f"p{page_number}_img{img_idx + 1}"

        img_path = _save_png(png_bytes, output_dir, fig_id)
        results.append(
            ExtractedFigure(
                figure_id=fig_id,
                page_number=page_number,
                caption=cap_text,
                width=width,
                height=height,
                bbox=(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
                source_type="raster",
                image_path=img_path,
                image_base64=_encode_png_base64(png_bytes),
            )
        )
    return results


def _cluster_vector_region_above_caption(
    page: fitz.Page,
    cap_rect: fitz.Rect,
    occupied_rects: list[fitz.Rect],
    prev_caption_bottom: float,
) -> fitz.Rect | None:
    """Find vector drawing union bbox above a figure caption (for matplotlib/TikZ vector plots)."""
    drawings = page.get_drawings()
    candidates: list[fitz.Rect] = []
    page_rect = page.rect
    search_top = max(0.0, prev_caption_bottom, cap_rect.y0 - 420.0)
    search_bottom = cap_rect.y0 + 4.0

    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        dr = fitz.Rect(r)
        # Skip page borders, empty rules, or tiny noise
        if dr.width > page_rect.width * 0.96 and dr.height > page_rect.height * 0.9:
            continue
        if dr.width < 1.0 and dr.height < 1.0:
            continue
        if dr.y1 < search_top or dr.y0 > search_bottom:
            continue
        if any(dr.intersects(occ) for occ in occupied_rects):
            continue
        candidates.append(dr)

    if len(candidates) < 4:
        return None

    # Exclude horizontal divider rules that span the whole page width with tiny height
    filtered = [r for r in candidates if not (r.height < 2.0 and r.width > page_rect.width * 0.75)]
    if len(filtered) < 3:
        filtered = candidates

    union = fitz.Rect(filtered[0])
    for r in filtered[1:]:
        union.include_rect(r)

    if union.width < _MIN_VECTOR_WIDTH or union.height < _MIN_VECTOR_HEIGHT:
        return None

    # Include nearby plot axis/tick text labels within expanded margin
    pad_x = 36.0
    pad_top = 20.0
    pad_bottom = 18.0
    crop = fitz.Rect(
        max(0.0, union.x0 - pad_x),
        max(0.0, union.y0 - pad_top),
        min(page_rect.width, union.x1 + 20.0),
        min(cap_rect.y0 - 2.0, union.y1 + pad_bottom),
    )
    if crop.width < _MIN_VECTOR_WIDTH or crop.height < _MIN_VECTOR_HEIGHT:
        return None
    return crop


def _extract_vector_figures(
    page: fitz.Page,
    page_number: int,
    captions: list[tuple[str, str, fitz.Rect]],
    used_captions: set[int],
    existing_rects: list[fitz.Rect],
    output_dir: Path | None,
) -> list[ExtractedFigure]:
    results: list[ExtractedFigure] = []
    ordered_captions = sorted(enumerate(captions), key=lambda pair: pair[1][2].y0)
    prev_bottom = 0.0
    for c_idx, (label, cap_text, cap_rect) in ordered_captions:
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
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        fig_id = f"p{page_number}_{slug}_vec"
        img_path = _save_png(png_bytes, output_dir, fig_id)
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
                image_path=img_path,
                image_base64=_encode_png_base64(png_bytes),
            )
        )
    return results


def _detect_title_hint(page: fitz.Page) -> str | None:
    """Estimate paper title from largest-font text spans on page 1."""
    try:
        info = page.get_text("dict")
    except Exception:
        return None
    scored: list[tuple[float, float, str]] = []
    for block in info.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            max_size = max(float(sp.get("size", 0.0)) for sp in spans)
            text = "".join(str(sp.get("text", "")) for sp in spans).strip()
            y0 = float(line.get("bbox", [0, 0, 0, 0])[1])
            if len(text) >= 4 and y0 < page.rect.height * 0.45:
                scored.append((max_size, -y0, text))
    if not scored:
        return None
    top_size = max(s[0] for s in scored)
    title_lines = [text for size, _ny, text in scored if size >= top_size - 0.5]
    title = " ".join(title_lines).strip()
    return title if title else None


def parse_pdf(pdf_bytes: bytes, output_dir: Path | None = None) -> ParsedPDF:
    """Parse PDF bytes into structured text and extracted raster/vector figures."""
    if not pdf_bytes:
        raise ValueError("PDF payload is empty.")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages: list[ParsedPage] = []
        figures: list[ExtractedFigure] = []
        text_chunks: list[str] = []
        title_hint: str | None = None

        for idx, page in enumerate(doc):
            page_num = idx + 1
            text = page.get_text("text") or ""
            if page_num == 1:
                title_hint = _detect_title_hint(page)
            pages.append(
                ParsedPage(
                    page_number=page_num,
                    text=text,
                    width=float(page.rect.width),
                    height=float(page.rect.height),
                )
            )
            text_chunks.append(f"--- PAGE {page_num} ---\n{text.strip()}")

            captions = _extract_captions(page)
            used_captions: set[int] = set()
            raster_figs = _extract_raster_figures(doc, page, page_num, captions, output_dir, used_captions)
            occupied = [fitz.Rect(*f.bbox) for f in raster_figs]
            vector_figs = _extract_vector_figures(page, page_num, captions, used_captions, occupied, output_dir)
            figures.extend(raster_figs)
            figures.extend(vector_figs)

        full_text = "\n\n".join(text_chunks)
        return ParsedPDF(
            pages=pages,
            full_text=full_text,
            figures=figures,
            title_hint=title_hint,
        )
    finally:
        doc.close()
