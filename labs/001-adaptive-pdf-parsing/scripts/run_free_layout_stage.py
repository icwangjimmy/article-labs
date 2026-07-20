from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from adaptive_pdf_lab.free_layout import extract_page_tables

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def load_truth() -> pd.DataFrame:
    files = sorted((ROOT / "data").glob("ground_truth*.csv"))
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def main() -> None:
    feature_path = RESULTS_DIR / "page_features.csv"
    if not feature_path.exists():
        raise SystemExit("Missing page_features.csv. Run run_experiment.py first.")

    paths = sorted((ROOT / "data" / "raw").glob("*.pdf"))
    paths += sorted((ROOT / "data" / "derived").glob("*.pdf"))
    lookup = {path.name: path for path in paths}
    pages = pd.read_csv(feature_path)
    layout_pages = pages.loc[pages["route"] == "layout"].copy()
    truth = load_truth()
    table_truth = {
        (str(row.document_id), int(row.page_num))
        for row in truth.itertuples()
        if str(row.page_type) == "flat_table"
    }

    details = []
    for row in layout_pages.itertuples():
        pdf = lookup.get(str(row.document_id))
        if pdf is None:
            continue
        detail = extract_page_tables(
            pdf,
            int(row.page_num),
            retry_text_strategy=bool(row.has_table_caption),
        )
        key = (str(row.document_id), int(row.page_num))
        detail["expected_table"] = key in table_truth
        details.append(detail)

    expected = [item for item in details if item["expected_table"]]
    non_table = [item for item in details if not item["expected_table"]]
    detected = sum(item["table_count"] > 0 for item in expected)
    false_tables = sum(item["table_count"] > 0 for item in non_table)
    metrics = {
        "layout_pages": len(details),
        "expected_table_pages": len(expected),
        "detected_table_pages": detected,
        "missed_table_pages": len(expected) - detected,
        "table_detection_recall": round(detected / len(expected), 4) if expected else 0.0,
        "non_table_layout_pages": len(non_table),
        "false_table_detections": false_tables,
        "total_elapsed_seconds": round(sum(item["elapsed_seconds"] for item in details), 6),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "free_layout_tables.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (RESULTS_DIR / "free_layout_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    flat_rows = [
        {
            key: value
            for key, value in item.items()
            if key != "tables"
        }
        for item in details
    ]
    pd.DataFrame(flat_rows).to_csv(
        RESULTS_DIR / "free_layout_pages.csv",
        index=False,
        encoding="utf-8",
    )
    metric_lines = "\n".join(f"- `{key}`：{value}" for key, value in metrics.items())
    summary = f"""# 免费布局升级层结果

该阶段只处理第一阶段路由为 `layout` 的页面，使用 PyMuPDF 内置表格检测；线框检测失败时，对带表格标题的页面重试文本对齐策略。

{metric_lines}

## 边界

- 表格召回率只覆盖人工标为 `flat_table` 的 8 个页面，不代表任意 PDF。
- 多栏页属于布局风险，但不应被强行解释为表格。
- `vision` 与 `ocr` 仍未接入本地模型；项目不会把推荐路由冒充解析结果。
"""
    (RESULTS_DIR / "free_layout_summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
