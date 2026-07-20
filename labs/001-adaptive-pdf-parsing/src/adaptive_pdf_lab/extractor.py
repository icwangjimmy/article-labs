from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import fitz
import numpy as np
import pandas as pd

_TABLE_CAPTION = re.compile(r"^\s*table\s+\d+", re.IGNORECASE)
_FIGURE_CAPTION = re.compile(r"^\s*(figure|fig\.)\s+\d+", re.IGNORECASE)


def _rect_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def _caption_has_nearby_image(
    caption_bbox: tuple[float, float, float, float],
    image_bboxes: list[tuple[float, float, float, float]],
    *,
    max_vertical_gap: float = 80.0,
) -> bool:
    """Require geometric evidence that a figure caption belongs to an image."""
    cx0, cy0, cx1, cy1 = caption_bbox
    caption_width = max(1.0, cx1 - cx0)
    for ix0, iy0, ix1, iy1 in image_bboxes:
        image_width = max(1.0, ix1 - ix0)
        horizontal_overlap = max(0.0, min(cx1, ix1) - max(cx0, ix0))
        overlap_ratio = horizontal_overlap / min(caption_width, image_width)
        if cy1 < iy0:
            vertical_gap = iy0 - cy1
        elif iy1 < cy0:
            vertical_gap = cy0 - iy1
        else:
            vertical_gap = 0.0
        if overlap_ratio >= 0.25 and vertical_gap <= max_vertical_gap:
            return True
    return False


def _significant_x_clusters(
    values: list[float],
    *,
    gap: float = 90.0,
    minimum_members: int = 3,
) -> int:
    """Count durable bands of line starts, ignoring isolated indents."""
    if not values:
        return 1
    ordered = sorted(values)
    clusters: list[list[float]] = [[ordered[0]]]
    for value in ordered[1:]:
        if value - clusters[-1][-1] > gap:
            clusters.append([value])
        else:
            clusters[-1].append(value)
    durable = [cluster for cluster in clusters if len(cluster) >= minimum_members]
    return max(1, len(durable))


def _route_page(row: pd.Series) -> tuple[str, list[str]]:
    reasons: list[str] = []

    if row["char_count"] < 40 and row["image_coverage"] >= 0.60:
        reasons.append("image_only_scan")
        return "ocr", reasons

    if row["has_table_caption"] and row["short_narrow_line_count"] >= 8:
        reasons.append("flattened_table_signature")
        return "layout", reasons

    if row["has_nearby_figure_image"] and row["opaque_image_count"] > 0:
        reasons.append("opaque_figure")
        return "vision", reasons

    if (
        row["opaque_image_count"] > 0
        and row["image_coverage"] >= 0.10
        and row["relative_char_density"] < 0.80
    ):
        reasons.append("image_with_sparse_text")
        return "vision", reasons

    if row["column_count"] >= 2:
        reasons.append(f"multi_column_{int(row['column_count'])}")
        return "layout", reasons

    if row["image_count"] > 0 and row["relative_char_density"] < 0.20:
        reasons.append("low_text_with_image")
        return "review", reasons

    return "baseline", reasons


def extract_pdf_features(pdf_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Extract line geometry, page signals and a deterministic route."""
    path = Path(pdf_path)
    started = time.perf_counter()
    document = fitz.open(path)
    metadata = document.metadata or {}
    line_rows: list[dict[str, Any]] = []
    page_rows: list[dict[str, Any]] = []

    for page_index, page in enumerate(document):
        page_num = page_index + 1
        page_rect = page.rect
        page_area = max(1.0, float(page_rect.width * page_rect.height))
        text_dict = page.get_text("dict", sort=True)
        page_lines: list[dict[str, Any]] = []

        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                text = "".join(str(span.get("text", "")) for span in spans).strip()
                if not text:
                    continue
                rect = fitz.Rect(spans[0]["bbox"])
                for span in spans[1:]:
                    rect |= fitz.Rect(span["bbox"])
                record = {
                    "document_id": path.name,
                    "page_num": page_num,
                    "line_num": len(page_lines) + 1,
                    "text": text,
                    "x0": float(rect.x0),
                    "y0": float(rect.y0),
                    "x1": float(rect.x1),
                    "y1": float(rect.y1),
                    "text_length": len(text),
                }
                page_lines.append(record)
                line_rows.append(record)

        text = page.get_text("text", sort=True)
        image_info = page.get_image_info(xrefs=True)
        image_bboxes = [tuple(float(v) for v in image.get("bbox", (0, 0, 0, 0))) for image in image_info]
        image_area = 0.0
        opaque_images = 0
        line_bboxes = [
            (line["x0"], line["y0"], line["x1"], line["y1"])
            for line in page_lines
        ]
        figure_caption_bboxes = [
            (line["x0"], line["y0"], line["x1"], line["y1"])
            for line in page_lines
            if _FIGURE_CAPTION.match(line["text"])
        ]
        has_nearby_figure_image = any(
            _caption_has_nearby_image(caption_bbox, image_bboxes)
            for caption_bbox in figure_caption_bboxes
        )
        for bbox in image_bboxes:
            x0, y0, x1, y1 = bbox
            image_area += max(0.0, x1 - x0) * max(0.0, y1 - y0)
            if not any(_rect_intersects(bbox, line_bbox) for line_bbox in line_bboxes):
                opaque_images += 1

        long_line_starts = [line["x0"] for line in page_lines if line["text_length"] >= 15]
        short_narrow = sum(
            1
            for line in page_lines
            if line["text_length"] <= 8 and (line["x1"] - line["x0"]) <= 65
        )
        page_rows.append(
            {
                "document_id": path.name,
                "page_num": page_num,
                "char_count": len(text.strip()),
                "line_count": len(page_lines),
                "image_count": len(image_bboxes),
                "opaque_image_count": opaque_images,
                "image_coverage": min(1.0, image_area / page_area),
                "has_table_caption": any(_TABLE_CAPTION.match(line["text"]) for line in page_lines),
                "has_figure_caption": bool(figure_caption_bboxes),
                "has_nearby_figure_image": has_nearby_figure_image,
                "short_narrow_line_count": short_narrow,
                "column_count": _significant_x_clusters(long_line_starts),
                "producer": metadata.get("producer", ""),
                "creator": metadata.get("creator", ""),
            }
        )

    document.close()
    pages = pd.DataFrame(page_rows)
    lines = pd.DataFrame(line_rows)
    positive_counts = pages.loc[pages["char_count"] > 0, "char_count"]
    median_chars = float(np.median(positive_counts)) if not positive_counts.empty else 1.0
    pages["relative_char_density"] = pages["char_count"] / max(1.0, median_chars)
    routed = pages.apply(_route_page, axis=1)
    pages["route"] = routed.map(lambda item: item[0])
    pages["reasons"] = routed.map(lambda item: ";".join(item[1]))
    pages["needs_escalation"] = pages["route"] != "baseline"
    timing = {
        "document_id": path.name,
        "pages": int(len(pages)),
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "median_char_count": median_chars,
    }
    return pages, lines, timing


def render_page(pdf_path: str | Path, page_num: int, output_path: str | Path, dpi: int = 120) -> None:
    path = Path(pdf_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    document = fitz.open(path)
    if page_num < 1 or page_num > len(document):
        document.close()
        raise ValueError(f"page {page_num} is outside 1..{len(document)} for {path.name}")
    page = document[page_num - 1]
    scale = dpi / 72.0
    pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    pixmap.save(output)
    document.close()
