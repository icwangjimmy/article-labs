from __future__ import annotations

import gc
import hashlib
import os
import re
import time
from difflib import SequenceMatcher
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import fitz

_STOP_TOKEN = re.compile(r"<end_of_utteranc(?:e)?>?", re.IGNORECASE)


def configure_local_runtime(root: str | Path) -> dict[str, Path]:
    project_root = Path(root).resolve()
    runtime_tmp = project_root / "tmp" / "runtime"
    hf_home = project_root / "models" / "huggingface"
    artifacts = project_root / "models" / "docling"
    runtime_tmp.mkdir(parents=True, exist_ok=True)
    hf_home.mkdir(parents=True, exist_ok=True)
    for name in ("TEMP", "TMP"):
        os.environ[name] = str(runtime_tmp)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DOCLING_DEVICE"] = "cuda"
    return {
        "root": project_root,
        "runtime_tmp": runtime_tmp,
        "hf_home": hf_home,
        "artifacts": artifacts,
    }


def make_single_page_pdf(
    source_pdf: str | Path,
    page_num: int,
    output_pdf: str | Path,
) -> Path:
    source = Path(source_pdf)
    output = Path(output_pdf)
    output.parent.mkdir(parents=True, exist_ok=True)
    document = fitz.open(source)
    try:
        if page_num < 1 or page_num > len(document):
            raise ValueError(f"page {page_num} is outside 1..{len(document)} for {source.name}")
        single = fitz.open()
        try:
            single.insert_pdf(document, from_page=page_num - 1, to_page=page_num - 1)
            pending = output.with_suffix(".pending.pdf")
            single.save(pending, deflate=True)
            pending.replace(output)
        finally:
            single.close()
    finally:
        document.close()
    return output


def render_page_png(
    source_pdf: str | Path,
    page_num: int,
    output_png: str | Path,
    *,
    dpi: int = 160,
) -> Path:
    source = Path(source_pdf)
    output = Path(output_png)
    output.parent.mkdir(parents=True, exist_ok=True)
    document = fitz.open(source)
    try:
        if page_num < 1 or page_num > len(document):
            raise ValueError(f"page {page_num} is outside 1..{len(document)} for {source.name}")
        page = document[page_num - 1]
        scale = dpi / 72.0
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        pending = output.with_suffix(".pending.png")
        pixmap.save(pending)
        pending.replace(output)
    finally:
        document.close()
    return output


def extract_baseline(source_pdf: str | Path, page_num: int) -> dict[str, Any]:
    started = time.perf_counter()
    document = fitz.open(source_pdf)
    try:
        page = document[page_num - 1]
        text = page.get_text("text", sort=True).strip()
        blocks = page.get_text("blocks", sort=True)
    finally:
        document.close()
    return {
        "backend": "pymupdf",
        "text": text,
        "text_chars": len(text),
        "block_count": len(blocks),
        "elapsed_seconds": round(time.perf_counter() - started, 6),
    }


class RapidOcrBackend:
    def __init__(self) -> None:
        from rapidocr import RapidOCR

        started = time.perf_counter()
        self.engine = RapidOCR()
        self.initialization_seconds = round(time.perf_counter() - started, 6)

    def extract(self, image_path: str | Path) -> dict[str, Any]:
        started = time.perf_counter()
        result = self.engine(str(image_path))
        texts = list(result.txts) if result.txts is not None else []
        raw_scores = result.scores if result.scores is not None else []
        scores = [float(value) for value in raw_scores]
        boxes = []
        raw_boxes = result.boxes if result.boxes is not None else []
        for box in raw_boxes:
            if hasattr(box, "tolist"):
                boxes.append(box.tolist())
            else:
                boxes.append(box)
        return {
            "backend": "rapidocr-onnxruntime-cpu",
            "text": "\n".join(texts),
            "text_chars": sum(len(text) for text in texts),
            "line_count": len(texts),
            "texts": texts,
            "scores": scores,
            "mean_confidence": round(sum(scores) / len(scores), 6) if scores else 0.0,
            "boxes": boxes,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
        }


def build_layout_converter(root: str | Path) -> Any:
    paths = configure_local_runtime(root)
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableStructureV2Options
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        artifacts_path=paths["artifacts"],
        accelerator_options=AcceleratorOptions(
            device=AcceleratorDevice.CUDA,
            num_threads=8,
        ),
        do_ocr=False,
        do_table_structure=True,
        table_structure_options=TableStructureV2Options(do_cell_matching=True),
        layout_batch_size=1,
        table_batch_size=1,
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        }
    )


def build_vision_converter(root: str | Path) -> Any:
    paths = configure_local_runtime(root)
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    picture_options = PdfPipelineOptions().picture_description_options.model_copy(
        update={
            "batch_size": 1,
            "scale": 2.0,
            "picture_area_threshold": 0.03,
            "prompt": (
                "Describe the diagram, transcribe its labels, and explain the "
                "direction of the arrows in two concise sentences."
            ),
            "generation_config": {
                "max_new_tokens": 160,
                "do_sample": False,
            },
        }
    )
    options = PdfPipelineOptions(
        artifacts_path=paths["artifacts"],
        accelerator_options=AcceleratorOptions(
            device=AcceleratorDevice.CUDA,
            num_threads=8,
        ),
        do_ocr=False,
        do_table_structure=False,
        do_picture_description=True,
        picture_description_options=picture_options,
        generate_picture_images=True,
        images_scale=2.0,
        layout_batch_size=1,
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        }
    )


def convert_with_docling(converter: Any, source_pdf: str | Path) -> dict[str, Any]:
    started = time.perf_counter()
    result = converter.convert(source_pdf)
    elapsed = time.perf_counter() - started
    payload = result.document.export_to_dict()
    markdown = result.document.export_to_markdown()
    descriptions = []
    for picture in payload.get("pictures", []):
        description = (picture.get("meta") or {}).get("description") or {}
        text = clean_vlm_text(str(description.get("text", "")))
        if text:
            descriptions.append(text)
    tables = []
    for table in payload.get("tables", []):
        data = table.get("data") or {}
        tables.append(
            {
                "num_rows": int(data.get("num_rows", 0)),
                "num_cols": int(data.get("num_cols", 0)),
                "grid": data.get("grid", []),
            }
        )
    return {
        "backend": "docling",
        "status": str(result.status),
        "markdown": markdown,
        "payload": payload,
        "text_chars": len(markdown),
        "table_count": len(tables),
        "tables": tables,
        "picture_count": len(payload.get("pictures", [])),
        "descriptions": descriptions,
        "elapsed_seconds": round(elapsed, 6),
    }


def clean_vlm_text(text: str) -> str:
    return _STOP_TOKEN.sub("", text).strip()


def normalize_text(text: str) -> str:
    return "".join(character.lower() for character in text if character.isalnum())


def text_similarity(expected: str, actual: str) -> float:
    left = normalize_text(expected)
    right = normalize_text(actual)
    if not left and not right:
        return 1.0
    return round(SequenceMatcher(None, left, right).ratio(), 6)


def control_ocr_expected() -> str:
    lines = ["Image-only scan control"]
    lines.extend(
        f"Scanned line {index}: these characters exist only as pixels in the final PDF."
        for index in range(1, 15)
    )
    return "\n".join(lines)


def control_vision_labels() -> set[str]:
    return {"SOURCE", "CHEAP", "HEAVY", "ANSWER"}


def label_recall(expected: set[str], text: str) -> float:
    upper = text.upper()
    found = sum(label in upper for label in expected)
    return round(found / len(expected), 6) if expected else 1.0


def reset_gpu_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def gpu_snapshot() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False}
    return {
        "cuda_available": True,
        "device": torch.cuda.get_device_name(0),
        "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 3),
        "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 3),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 3),
        "vram_mb": round(torch.cuda.get_device_properties(0).total_memory / 1024**2, 3),
    }


def release_gpu_models(*objects: Any) -> None:
    del objects
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model_manifest(model_root: str | Path) -> dict[str, Any]:
    root = Path(model_root)
    files = []
    total_bytes = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "model_manifest.json":
            continue
        size = path.stat().st_size
        total_bytes += size
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": size,
                "sha256": sha256(path),
            }
        )
    return {
        "root": str(root),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }


def installed_versions(names: list[str]) -> dict[str, str]:
    output = {}
    for name in names:
        try:
            output[name] = version(name)
        except PackageNotFoundError:
            output[name] = "not-installed"
    return output
