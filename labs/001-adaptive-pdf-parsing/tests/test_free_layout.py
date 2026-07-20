from __future__ import annotations

from pathlib import Path

from adaptive_pdf_lab.free_layout import extract_page_tables

ROOT = Path(__file__).resolve().parents[1]
CONTROL_PDF = ROOT / "data" / "derived" / "synthetic-mixed-layout.pdf"


def test_control_table_is_extracted() -> None:
    result = extract_page_tables(CONTROL_PDF, 2)
    assert result["table_count"] == 1
    assert result["tables"][0]["row_count"] == 12
    assert result["tables"][0]["col_count"] == 4
    assert result["tables"][0]["cells"][0] == ["ID", "Q1", "Q2", "Q3"]


def test_two_column_page_is_not_forced_into_a_table() -> None:
    result = extract_page_tables(CONTROL_PDF, 4, retry_text_strategy=False)
    assert result["table_count"] == 0
