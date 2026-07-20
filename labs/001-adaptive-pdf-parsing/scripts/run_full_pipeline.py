from __future__ import annotations

import json
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from adaptive_pdf_lab.full_pipeline import (
    RapidOcrBackend,
    build_layout_converter,
    build_model_manifest,
    build_vision_converter,
    configure_local_runtime,
    control_ocr_expected,
    control_vision_labels,
    convert_with_docling,
    extract_baseline,
    gpu_snapshot,
    installed_versions,
    label_recall,
    make_single_page_pdf,
    release_gpu_models,
    render_page_png,
    reset_gpu_peak,
    sha256,
    text_similarity,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "full_pipeline"
PAGE_DIR = RESULTS_DIR / "pages"
PREVIEW_DIR = RESULTS_DIR / "previews"
TMP_PDF_DIR = ROOT / "tmp" / "pdfs" / "adaptive_pages"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def page_stem(document_id: str, page_num: int) -> str:
    return f"{Path(document_id).stem}-p{page_num:03d}"


def load_truth() -> pd.DataFrame:
    files = sorted((ROOT / "data").glob("ground_truth*.csv"))
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def compact_record(detail: dict[str, Any]) -> dict[str, Any]:
    result = detail.get("result", {})
    ocr = detail.get("ocr", {})
    return {
        "document_id": detail["document_id"],
        "page_num": detail["page_num"],
        "route": detail["route"],
        "backend": detail["backend"],
        "status": detail["status"],
        "elapsed_seconds": round(float(detail.get("elapsed_seconds", 0.0)), 6),
        "text_chars": int(result.get("text_chars", ocr.get("text_chars", 0))),
        "table_count": int(result.get("table_count", 0)),
        "picture_count": int(result.get("picture_count", 0)),
        "description_count": len(result.get("descriptions", [])),
        "ocr_line_count": int(ocr.get("line_count", 0)),
        "ocr_mean_confidence": float(ocr.get("mean_confidence", 0.0)),
        "error": detail.get("error", ""),
    }


def save_page_detail(detail: dict[str, Any]) -> None:
    stem = page_stem(detail["document_id"], detail["page_num"])
    write_json(PAGE_DIR / f"{stem}.json", detail)
    result = detail.get("result", {})
    markdown = result.get("markdown") or result.get("text") or detail.get("ocr", {}).get("text", "")
    if markdown:
        (PAGE_DIR / f"{stem}.md").write_text(str(markdown), encoding="utf-8")


def table_text_grid(detail: dict[str, Any]) -> list[list[str]]:
    tables = detail.get("result", {}).get("tables", [])
    if not tables:
        return []
    return [
        [str(cell.get("text", "")).strip() for cell in row]
        for row in tables[0].get("grid", [])
    ]


def main() -> None:
    started_all = time.perf_counter()
    paths = configure_local_runtime(ROOT)
    for directory in (RESULTS_DIR, PAGE_DIR, PREVIEW_DIR, TMP_PDF_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    feature_path = ROOT / "results" / "page_features.csv"
    if not feature_path.exists():
        raise SystemExit("Missing results/page_features.csv. Run run_experiment.py first.")
    features = pd.read_csv(feature_path)
    truth = load_truth()
    pdf_paths = sorted((ROOT / "data" / "raw").glob("*.pdf"))
    pdf_paths += sorted((ROOT / "data" / "derived").glob("*.pdf"))
    lookup = {path.name: path for path in pdf_paths}
    details: dict[tuple[str, int], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    assets: dict[tuple[str, int], dict[str, Path]] = {}

    print("phase=baseline", flush=True)
    for row in features.loc[features["route"] == "baseline"].itertuples():
        key = (str(row.document_id), int(row.page_num))
        result = extract_baseline(lookup[key[0]], key[1])
        detail = {
            "document_id": key[0],
            "page_num": key[1],
            "route": "baseline",
            "backend": result["backend"],
            "status": "success",
            "elapsed_seconds": result["elapsed_seconds"],
            "result": result,
        }
        details[key] = detail
        records.append(compact_record(detail))
        save_page_detail(detail)

    print("phase=prepare-escalated-pages", flush=True)
    for row in features.loc[features["route"] != "baseline"].itertuples():
        key = (str(row.document_id), int(row.page_num))
        stem = page_stem(*key)
        single_pdf = make_single_page_pdf(
            lookup[key[0]],
            key[1],
            TMP_PDF_DIR / f"{stem}.pdf",
        )
        preview = render_page_png(
            lookup[key[0]],
            key[1],
            PREVIEW_DIR / f"{stem}.png",
        )
        assets[key] = {"pdf": single_pdf, "preview": preview}

    print("phase=rapidocr-init", flush=True)
    rapidocr = RapidOcrBackend()

    print("phase=ocr", flush=True)
    for row in features.loc[features["route"] == "ocr"].itertuples():
        key = (str(row.document_id), int(row.page_num))
        try:
            result = rapidocr.extract(assets[key]["preview"])
            detail = {
                "document_id": key[0],
                "page_num": key[1],
                "route": "ocr",
                "backend": result["backend"],
                "status": "success",
                "elapsed_seconds": result["elapsed_seconds"],
                "result": result,
                "ocr": result,
            }
        except Exception as exc:
            detail = {
                "document_id": key[0],
                "page_num": key[1],
                "route": "ocr",
                "backend": "rapidocr-onnxruntime-cpu",
                "status": "failed",
                "elapsed_seconds": 0.0,
                "error": repr(exc),
            }
        details[key] = detail
        records.append(compact_record(detail))
        save_page_detail(detail)
        print(f"ocr {key[0]} p{key[1]} {detail['status']}", flush=True)

    print("phase=layout-docling-cuda", flush=True)
    reset_gpu_peak()
    layout_converter = build_layout_converter(ROOT)
    for row in features.loc[features["route"] == "layout"].itertuples():
        key = (str(row.document_id), int(row.page_num))
        try:
            result = convert_with_docling(layout_converter, assets[key]["pdf"])
            detail = {
                "document_id": key[0],
                "page_num": key[1],
                "route": "layout",
                "backend": "docling-layout-heron-tableformer-v2-cuda",
                "status": "success" if "SUCCESS" in result["status"] else "failed",
                "elapsed_seconds": result["elapsed_seconds"],
                "result": result,
            }
        except Exception as exc:
            detail = {
                "document_id": key[0],
                "page_num": key[1],
                "route": "layout",
                "backend": "docling-layout-heron-tableformer-v2-cuda",
                "status": "failed",
                "elapsed_seconds": 0.0,
                "error": repr(exc),
            }
        details[key] = detail
        records.append(compact_record(detail))
        save_page_detail(detail)
        print(f"layout {key[0]} p{key[1]} {detail['status']}", flush=True)
    layout_gpu = gpu_snapshot()
    layout_converter = None
    release_gpu_models()

    print("phase=vision-docling-smolvlm-cuda-plus-rapidocr", flush=True)
    reset_gpu_peak()
    vision_converter = build_vision_converter(ROOT)
    for row in features.loc[features["route"] == "vision"].itertuples():
        key = (str(row.document_id), int(row.page_num))
        page_started = time.perf_counter()
        try:
            result = convert_with_docling(vision_converter, assets[key]["pdf"])
            ocr = rapidocr.extract(assets[key]["preview"])
            detail = {
                "document_id": key[0],
                "page_num": key[1],
                "route": "vision",
                "backend": "docling-smolvlm-cuda-plus-rapidocr-cpu",
                "status": "success" if "SUCCESS" in result["status"] else "failed",
                "elapsed_seconds": round(time.perf_counter() - page_started, 6),
                "result": result,
                "ocr": ocr,
            }
        except Exception as exc:
            detail = {
                "document_id": key[0],
                "page_num": key[1],
                "route": "vision",
                "backend": "docling-smolvlm-cuda-plus-rapidocr-cpu",
                "status": "failed",
                "elapsed_seconds": round(time.perf_counter() - page_started, 6),
                "error": repr(exc),
            }
        details[key] = detail
        records.append(compact_record(detail))
        save_page_detail(detail)
        print(f"vision {key[0]} p{key[1]} {detail['status']}", flush=True)
    vision_gpu = gpu_snapshot()
    vision_converter = None
    release_gpu_models()

    record_frame = pd.DataFrame(records).sort_values(["document_id", "page_num"])
    record_frame.to_csv(RESULTS_DIR / "page_results.csv", index=False, encoding="utf-8")
    write_json(RESULTS_DIR / "page_results.json", records)

    successful = int((record_frame["status"] == "success").sum())
    by_route: dict[str, dict[str, Any]] = {}
    for route, group in record_frame.groupby("route", sort=True):
        elapsed = [float(value) for value in group["elapsed_seconds"]]
        by_route[str(route)] = {
            "pages": int(len(group)),
            "successful": int((group["status"] == "success").sum()),
            "total_seconds": round(sum(elapsed), 6),
            "mean_seconds": round(statistics.mean(elapsed), 6) if elapsed else 0.0,
        }

    flat_table_keys = {
        (str(row.document_id), int(row.page_num))
        for row in truth.itertuples()
        if str(row.page_type) == "flat_table"
    }
    layout_scored = [details[key] for key in flat_table_keys if key in details]
    layout_detected = sum(item.get("result", {}).get("table_count", 0) > 0 for item in layout_scored)
    control_table_key = ("synthetic-mixed-layout.pdf", 2)
    control_table_expected = [["ID", "Q1", "Q2", "Q3"]]
    control_table_expected.extend(
        [[f"R{index}", str(index), str(index + 1), str(index + 2)] for index in range(1, 12)]
    )
    control_table_actual = table_text_grid(details.get(control_table_key, {}))

    ocr_key = ("synthetic-mixed-layout.pdf", 5)
    ocr_actual = details.get(ocr_key, {}).get("ocr", {}).get("text", "")
    vision_key = ("synthetic-mixed-layout.pdf", 3)
    vision_detail = details.get(vision_key, {})
    vision_ocr_text = vision_detail.get("ocr", {}).get("text", "")
    vision_vlm_text = " ".join(vision_detail.get("result", {}).get("descriptions", []))

    metrics = {
        "pages": int(len(record_frame)),
        "successful_pages": successful,
        "failed_pages": int(len(record_frame) - successful),
        "execution_success_rate": round(successful / len(record_frame), 6),
        "by_route": by_route,
        "layout": {
            "scored_flat_table_pages": len(layout_scored),
            "detected_flat_table_pages": layout_detected,
            "table_localization_recall": round(layout_detected / len(layout_scored), 6) if layout_scored else 0.0,
            "controlled_grid_exact_match": control_table_actual == control_table_expected,
            "controlled_grid_shape": [
                len(control_table_actual),
                len(control_table_actual[0]) if control_table_actual else 0,
            ],
            "public_complex_table_structure_scored": False,
        },
        "ocr_control": {
            "text_similarity": text_similarity(control_ocr_expected(), ocr_actual),
            "recognized_lines": int(details.get(ocr_key, {}).get("ocr", {}).get("line_count", 0)),
            "mean_confidence": float(details.get(ocr_key, {}).get("ocr", {}).get("mean_confidence", 0.0)),
        },
        "vision_control": {
            "expected_labels": sorted(control_vision_labels()),
            "rapidocr_label_recall": label_recall(control_vision_labels(), vision_ocr_text),
            "vlm_label_recall": label_recall(control_vision_labels(), vision_vlm_text),
            "vlm_descriptions": vision_detail.get("result", {}).get("descriptions", []),
        },
        "gpu": {
            "layout_phase": layout_gpu,
            "vision_phase": vision_gpu,
        },
        "rapidocr_initialization_seconds": rapidocr.initialization_seconds,
        "total_wall_seconds": round(time.perf_counter() - started_all, 6),
    }
    write_json(RESULTS_DIR / "metrics.json", metrics)

    model_manifest = build_model_manifest(paths["artifacts"])
    write_json(ROOT / "models" / "model_manifest.json", model_manifest)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "offline_inference": True,
        "paid_api_calls": 0,
        "packages": installed_versions(
            [
                "docling",
                "docling-core",
                "docling-ibm-models",
                "docling-parse",
                "rapidocr",
                "onnxruntime",
                "torch",
                "torchvision",
                "pymupdf",
                "pandas",
                "numpy",
            ]
        ),
        "inputs": [
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in pdf_paths
        ],
        "models": {
            "manifest": "models/model_manifest.json",
            "file_count": model_manifest["file_count"],
            "total_bytes": model_manifest["total_bytes"],
        },
        "metrics": metrics,
    }
    write_json(RESULTS_DIR / "manifest.json", manifest)

    summary = f"""# 自适应 PDF 全链路免费实验

生成时间：{manifest['created_at']}

## 执行结果

- 总页数：{metrics['pages']}
- 成功页：{metrics['successful_pages']}
- 失败页：{metrics['failed_pages']}
- 总墙钟时间：{metrics['total_wall_seconds']} 秒
- Docling 表格定位召回：{metrics['layout']['detected_flat_table_pages']}/{metrics['layout']['scored_flat_table_pages']}
- 受控 12×4 网格精确匹配：{metrics['layout']['controlled_grid_exact_match']}
- RapidOCR 受控扫描文本相似度：{metrics['ocr_control']['text_similarity']}
- 受控图示标签召回：RapidOCR={metrics['vision_control']['rapidocr_label_recall']}；SmolVLM={metrics['vision_control']['vlm_label_recall']}
- 布局阶段 GPU 峰值：{metrics['gpu']['layout_phase'].get('peak_allocated_mb', 0)} MB
- 视觉阶段 GPU 峰值：{metrics['gpu']['vision_phase'].get('peak_allocated_mb', 0)} MB

## 路由执行栈

- baseline：PyMuPDF CPU。
- layout：Docling Layout Heron + TableFormer V2，CUDA。
- ocr：RapidOCR PP-OCRv6 small，ONNX Runtime CPU。
- vision：Docling SmolVLM 256M，CUDA；RapidOCR 补充图中文字。

## 解释边界

- 所有模型和虚拟环境均冻结在文章目录；推理阶段强制离线，付费 API 调用为 0。
- SmolVLM 是轻量模型，图示描述可能漏节点或误读箭头；因此不能替代人工复核。
- 表格定位成功不等于复杂表格结构完全正确；公开复杂表格结构未计准确率。
- 表格和 OCR 指标来自定向受控页及人工标注页，不能外推到任意 PDF。
- Tesseract 未安装；本轮以 RapidOCR 为主，不为了增加组件数量而重复 OCR。
"""
    (RESULTS_DIR / "summary.md").write_text(summary, encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
