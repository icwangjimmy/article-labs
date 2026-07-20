from __future__ import annotations

from adaptive_pdf_lab.full_pipeline import (
    clean_vlm_text,
    control_ocr_expected,
    control_vision_labels,
    label_recall,
    text_similarity,
)


def test_vlm_stop_token_is_removed() -> None:
    assert clean_vlm_text("A diagram.<end_of_utterance>") == "A diagram."


def test_ocr_control_has_expected_lines() -> None:
    assert len(control_ocr_expected().splitlines()) == 15


def test_text_similarity_ignores_case_and_spacing() -> None:
    assert text_similarity("Hello PDF", "hello\npdf") == 1.0


def test_label_recall_reports_partial_match() -> None:
    assert label_recall(control_vision_labels(), "SOURCE CHEAP ANSWER") == 0.75
