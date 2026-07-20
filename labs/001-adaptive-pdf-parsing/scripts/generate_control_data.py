from __future__ import annotations

import csv
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = ROOT / "data" / "derived"
GROUND_TRUTH = ROOT / "data" / "ground_truth.csv"


def add_normal_page(document: fitz.Document) -> None:
    page = document.new_page(width=612, height=792)
    page.insert_text((50, 60), "Native text control page", fontsize=18)
    lines = [
        "This page is deliberately simple and should stay on the baseline parser.",
        "Each sentence is native PDF text with a predictable reading order.",
        "The page contains no raster image, table grid, or multi-column layout.",
        "A cheap parser should recover the complete text without escalation.",
    ]
    for index in range(8):
        text = lines[index % len(lines)]
        page.insert_text((50, 105 + index * 42), text, fontsize=11)


def add_table_page(document: fitz.Document) -> None:
    page = document.new_page(width=612, height=792)
    page.insert_text((50, 55), "Table 1: Controlled short-cell grid", fontsize=14)
    x_positions = [50, 170, 290, 410, 540]
    top = 95
    row_height = 36
    for row in range(13):
        y = top + row * row_height
        page.draw_line((x_positions[0], y), (x_positions[-1], y), color=(0, 0, 0), width=0.7)
    for x in x_positions:
        page.draw_line((x, top), (x, top + 12 * row_height), color=(0, 0, 0), width=0.7)
    headers = ["ID", "Q1", "Q2", "Q3"]
    for column, text in enumerate(headers):
        page.insert_text((x_positions[column] + 8, top + 23), text, fontsize=9)
    for row in range(1, 12):
        values = [f"R{row}", str(row), str(row + 1), str(row + 2)]
        for column, text in enumerate(values):
            page.insert_text(
                (x_positions[column] + 8, top + row * row_height + 23),
                text,
                fontsize=9,
            )


def diagram_png() -> bytes:
    diagram = fitz.open()
    page = diagram.new_page(width=600, height=330)
    boxes = [
        (fitz.Rect(35, 115, 165, 205), "SOURCE"),
        (fitz.Rect(235, 55, 365, 145), "CHEAP"),
        (fitz.Rect(235, 190, 365, 280), "HEAVY"),
        (fitz.Rect(435, 115, 565, 205), "ANSWER"),
    ]
    for rect, label in boxes:
        page.draw_rect(rect, color=(0.1, 0.2, 0.5), fill=(0.88, 0.92, 1.0), width=2)
        page.insert_textbox(rect, label, fontsize=16, align=fitz.TEXT_ALIGN_CENTER)
    page.draw_line((165, 160), (235, 100), color=(0.1, 0.2, 0.5), width=3)
    page.draw_line((165, 160), (235, 235), color=(0.1, 0.2, 0.5), width=3)
    page.draw_line((365, 100), (435, 160), color=(0.1, 0.2, 0.5), width=3)
    page.draw_line((365, 235), (435, 160), color=(0.1, 0.2, 0.5), width=3)
    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    payload = pixmap.tobytes("png")
    diagram.close()
    return payload


def add_figure_page(document: fitz.Document, image: bytes) -> None:
    page = document.new_page(width=612, height=792)
    page.insert_text((50, 55), "Figure 1: Rasterized routing diagram", fontsize=14)
    page.insert_text(
        (50, 90),
        "The labels inside the image are intentionally unavailable to text extraction.",
        fontsize=10,
    )
    page.insert_image(fitz.Rect(50, 140, 562, 422), stream=image)
    page.insert_text(
        (50, 470),
        "A vision-capable parser is required to recover the nodes and arrows.",
        fontsize=11,
    )


def add_two_column_page(document: fitz.Document) -> None:
    page = document.new_page(width=612, height=792)
    page.insert_text((50, 55), "Two-column layout control", fontsize=16)
    left = "Left column explains the baseline parser and its inexpensive text extraction."
    right = "Right column explains the escalation route and its additional processing cost."
    for row in range(10):
        y = 100 + row * 48
        page.insert_textbox(fitz.Rect(50, y, 275, y + 38), f"{row + 1}. {left}", fontsize=9)
        page.insert_textbox(fitz.Rect(335, y, 560, y + 38), f"{row + 1}. {right}", fontsize=9)


def add_scan_page(document: fitz.Document) -> None:
    source = fitz.open()
    page = source.new_page(width=612, height=792)
    page.insert_text((55, 70), "Image-only scan control", fontsize=20)
    for row in range(14):
        page.insert_text(
            (55, 120 + row * 38),
            f"Scanned line {row + 1}: these characters exist only as pixels in the final PDF.",
            fontsize=10,
        )
    pixmap = page.get_pixmap(matrix=fitz.Matrix(150 / 72, 150 / 72), alpha=False)
    image = pixmap.tobytes("jpeg", jpg_quality=82)
    source.close()
    target = document.new_page(width=612, height=792)
    target.insert_image(target.rect, stream=image)


def main() -> None:
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    output = DERIVED_DIR / "synthetic-mixed-layout.pdf"
    document = fitz.open()
    add_normal_page(document)
    add_table_page(document)
    add_figure_page(document, diagram_png())
    add_two_column_page(document)
    add_scan_page(document)
    document.save(output, deflate=True)
    document.close()

    rows = [
        ["synthetic-mixed-layout.pdf", 1, "native_text", 0, "baseline", "simple negative control"],
        ["synthetic-mixed-layout.pdf", 2, "flat_table", 1, "layout", "short cells with table caption"],
        ["synthetic-mixed-layout.pdf", 3, "opaque_figure", 1, "vision", "diagram labels exist only in pixels"],
        ["synthetic-mixed-layout.pdf", 4, "two_column", 1, "layout", "two durable line-start bands"],
        ["synthetic-mixed-layout.pdf", 5, "image_only_scan", 1, "ocr", "full-page raster image with no text layer"],
    ]
    GROUND_TRUTH.parent.mkdir(parents=True, exist_ok=True)
    with GROUND_TRUTH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "document_id",
                "page_num",
                "page_type",
                "expected_escalation",
                "expected_route",
                "label_note",
                "label_set",
                "selection_basis",
            ]
        )
        writer.writerows([row + ["synthetic_control", "designed_control"] for row in rows])

    print(f"generated: {output}")
    print(f"ground truth: {GROUND_TRUTH}")


if __name__ == "__main__":
    main()
