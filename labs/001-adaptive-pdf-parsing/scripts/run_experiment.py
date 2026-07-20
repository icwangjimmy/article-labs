from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import fitz
import numpy as np
import pandas as pd

from adaptive_pdf_lab.extractor import extract_pdf_features, render_page

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DERIVED_DIR = ROOT / "data" / "derived"
RESULTS_DIR = ROOT / "results"
GROUND_TRUTH_GLOB = "ground_truth*.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric_summary(scored: pd.DataFrame) -> dict[str, float | int]:
    expected = scored["expected_escalation"].astype(bool)
    predicted = scored["needs_escalation"].astype(bool)
    tp = int((expected & predicted).sum())
    tn = int((~expected & ~predicted).sum())
    fp = int((~expected & predicted).sum())
    fn = int((expected & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(scored) if len(scored) else 0.0
    route_accuracy = float((scored["route"] == scored["expected_route"]).mean()) if len(scored) else 0.0
    return {
        "scored_pages": int(len(scored)),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "route_accuracy": round(route_accuracy, 4),
    }


def load_ground_truth() -> pd.DataFrame:
    truth_files = sorted((ROOT / "data").glob(GROUND_TRUTH_GLOB))
    if not truth_files:
        return pd.DataFrame()
    frames = [pd.read_csv(path) for path in truth_files]
    truth = pd.concat(frames, ignore_index=True)
    duplicate = truth.duplicated(["document_id", "page_num"], keep=False)
    if duplicate.any():
        keys = truth.loc[duplicate, ["document_id", "page_num"]].drop_duplicates()
        raise ValueError(f"Duplicate ground-truth keys:\n{keys.to_string(index=False)}")
    return truth


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preview_dir = RESULTS_DIR / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(RAW_DIR.glob("*.pdf")) + sorted(DERIVED_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit("No PDFs found. Run download_public_data.py and generate_control_data.py first.")

    all_pages: list[pd.DataFrame] = []
    all_lines: list[pd.DataFrame] = []
    timings: list[dict[str, object]] = []
    inputs: list[dict[str, object]] = []
    pdf_lookup: dict[str, Path] = {}

    for pdf in pdfs:
        pages, lines, timing = extract_pdf_features(pdf)
        all_pages.append(pages)
        all_lines.append(lines)
        timings.append(timing)
        pdf_lookup[pdf.name] = pdf
        inputs.append({"path": str(pdf.relative_to(ROOT)), "bytes": pdf.stat().st_size, "sha256": sha256(pdf)})

    page_features = pd.concat(all_pages, ignore_index=True)
    line_features = pd.concat(all_lines, ignore_index=True) if all_lines else pd.DataFrame()
    page_features.to_csv(RESULTS_DIR / "page_features.csv", index=False, encoding="utf-8")
    line_features.to_csv(RESULTS_DIR / "line_features.csv", index=False, encoding="utf-8")
    pd.DataFrame(timings).to_csv(RESULTS_DIR / "timings.csv", index=False, encoding="utf-8")

    truth = load_ground_truth()
    if not truth.empty:
        scored = page_features.merge(truth, on=["document_id", "page_num"], how="inner")
        metrics = metric_summary(scored)
        if "label_set" in scored:
            metrics["by_label_set"] = {
                str(label_set): metric_summary(group)
                for label_set, group in scored.groupby("label_set", sort=True)
            }
        scored.to_csv(RESULTS_DIR / "scored_pages.csv", index=False, encoding="utf-8")
    else:
        scored = pd.DataFrame()
        metrics = {"scored_pages": 0}

    flagged = page_features.loc[page_features["needs_escalation"]].copy()
    flagged.to_csv(RESULTS_DIR / "flagged_pages.csv", index=False, encoding="utf-8")

    review_keys = set(zip(flagged["document_id"], flagged["page_num"]))
    if not truth.empty:
        review_keys.update(zip(truth["document_id"], truth["page_num"]))
    for document_id, page_num in sorted(review_keys):
        pdf = pdf_lookup.get(str(document_id))
        if pdf is None:
            continue
        output = preview_dir / f"{Path(str(document_id)).stem}-p{int(page_num):03d}.png"
        render_page(pdf, int(page_num), output)

    routes = page_features["route"].value_counts().sort_index().to_dict()
    elapsed = float(pd.DataFrame(timings)["elapsed_seconds"].sum())
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pymupdf": fitz.VersionBind,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "inputs": inputs,
        "total_pages": int(len(page_features)),
        "total_elapsed_seconds": round(elapsed, 6),
        "routes": {str(key): int(value) for key, value in routes.items()},
        "metrics": metrics,
    }
    (RESULTS_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    route_lines = "\n".join(f"- `{route}`：{count} 页" for route, count in routes.items())
    headline_metrics = {key: value for key, value in metrics.items() if key != "by_label_set"}
    metric_lines = "\n".join(f"- `{key}`：{value}" for key, value in headline_metrics.items())
    label_set_lines = ""
    if "by_label_set" in metrics:
        blocks = []
        for label_set, label_metrics in metrics["by_label_set"].items():
            values = "；".join(f"{key}={value}" for key, value in label_metrics.items())
            blocks.append(f"- `{label_set}`：{values}")
        label_set_lines = "\n## 分标注集指标\n\n" + "\n".join(blocks) + "\n"
    summary = f"""# 自适应 PDF 廉价路由实验结果

生成时间：{manifest['created_at']}

## 运行概况

- 输入 PDF：{len(pdfs)} 份
- 总页数：{len(page_features)}
- PyMuPDF 总处理时间：{elapsed:.4f} 秒
- 被升级页面：{len(flagged)}

## 路由分布

{route_lines}

## 带真值页面指标

{metric_lines}
{label_set_lines}

## 解释边界

- 当前指标只覆盖 `data/ground_truth*.csv` 中已标注的页面。
- `public_manual` 包含全部公共 PDF 命中页和一组固定的基线抽查页；这不是随机抽样，不能把召回率外推到所有 PDF。
- `baseline` 代表无需升级，不代表下游答案必然正确。
- `layout`、`vision`、`ocr` 只是推荐路由；本轮没有实际调用深解析器。
- 公共 PDF 的标注来自 `results/previews/` 的人工视觉复核。
"""
    (RESULTS_DIR / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
