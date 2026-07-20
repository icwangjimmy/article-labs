from __future__ import annotations

import pandas as pd

from adaptive_pdf_lab.extractor import (
    _caption_has_nearby_image,
    _route_page,
    _significant_x_clusters,
)


def row(**overrides: object) -> pd.Series:
    values: dict[str, object] = {
        "char_count": 800,
        "image_coverage": 0.0,
        "has_table_caption": False,
        "short_narrow_line_count": 0,
        "has_figure_caption": False,
        "has_nearby_figure_image": False,
        "opaque_image_count": 0,
        "relative_char_density": 1.0,
        "column_count": 1,
        "image_count": 0,
    }
    values.update(overrides)
    return pd.Series(values)


def test_native_text_stays_on_baseline() -> None:
    assert _route_page(row())[0] == "baseline"


def test_image_only_page_routes_to_ocr() -> None:
    assert _route_page(row(char_count=0, image_coverage=0.98, image_count=1))[0] == "ocr"


def test_flat_table_routes_to_layout() -> None:
    assert _route_page(row(has_table_caption=True, short_narrow_line_count=12))[0] == "layout"


def test_opaque_captioned_figure_routes_to_vision() -> None:
    assert _route_page(
        row(
            has_figure_caption=True,
            has_nearby_figure_image=True,
            opaque_image_count=1,
            image_count=1,
            image_coverage=0.25,
        )
    )[0] == "vision"


def test_figure_list_without_nearby_image_stays_on_baseline() -> None:
    assert _route_page(
        row(
            has_figure_caption=True,
            has_nearby_figure_image=False,
            opaque_image_count=4,
            image_count=4,
            image_coverage=0.03,
        )
    )[0] == "baseline"


def test_caption_image_geometry_requires_proximity() -> None:
    caption = (72.0, 400.0, 540.0, 418.0)
    nearby = [(180.0, 260.0, 430.0, 350.0)]
    distant = [(83.0, 168.0, 539.0, 176.0)]
    assert _caption_has_nearby_image(caption, nearby)
    assert not _caption_has_nearby_image(caption, distant)


def test_two_durable_x_bands_are_detected() -> None:
    values = [50, 51, 52, 53, 330, 331, 332, 333]
    assert _significant_x_clusters(values) == 2
