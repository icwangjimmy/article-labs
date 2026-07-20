from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import fitz


def extract_page_tables(
    pdf_path: str | Path,
    page_num: int,
    *,
    retry_text_strategy: bool = True,
) -> dict[str, Any]:
    """Run PyMuPDF's local table finder with a text-alignment fallback."""
    path = Path(pdf_path)
    started = time.perf_counter()
    document = fitz.open(path)
    try:
        if page_num < 1 or page_num > len(document):
            raise ValueError(f"page {page_num} is outside 1..{len(document)} for {path.name}")
        page = document[page_num - 1]
        found = page.find_tables()
        mode = "lines"
        if not found.tables and retry_text_strategy:
            found = page.find_tables(
                vertical_strategy="text",
                horizontal_strategy="text",
            )
            mode = "text"
        tables = []
        for index, table in enumerate(found.tables, start=1):
            tables.append(
                {
                    "table_index": index,
                    "bbox": [round(float(value), 3) for value in table.bbox],
                    "row_count": int(table.row_count),
                    "col_count": int(table.col_count),
                    "cells": table.extract(),
                }
            )
        return {
            "document_id": path.name,
            "page_num": int(page_num),
            "detector_mode": mode,
            "table_count": len(tables),
            "tables": tables,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
        }
    finally:
        document.close()
