from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

SOURCES = [
    {
        "filename": "attention-is-all-you-need.pdf",
        "title": "Attention Is All You Need",
        "url": "https://arxiv.org/pdf/1706.03762",
        "source_page": "https://arxiv.org/abs/1706.03762",
    },
    {
        "filename": "nist-csf-2.0.pdf",
        "title": "The NIST Cybersecurity Framework (CSF) 2.0",
        "url": "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=957258",
        "source_page": "https://www.nist.gov/publications/nist-cybersecurity-framework-csf-20",
    },
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(source: dict[str, str]) -> dict[str, str | int]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    destination = RAW_DIR / source["filename"]
    temporary = destination.with_suffix(".download")
    request = urllib.request.Request(
        source["url"],
        headers={"User-Agent": "AutoArticleCreation adaptive-pdf research/0.1"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        temporary.write_bytes(response.read())
    if not temporary.read_bytes().startswith(b"%PDF"):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"{source['url']} did not return a PDF")
    temporary.replace(destination)
    return {
        **source,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "bytes": destination.stat().st_size,
        "sha256": sha256(destination),
    }


def main() -> None:
    records = [download(source) for source in SOURCES]
    provenance = RAW_DIR / "provenance.json"
    provenance.write_text(
        json.dumps({"sources": records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for record in records:
        print(f"{record['filename']}: {record['bytes']} bytes, sha256={record['sha256']}")
    print(f"provenance: {provenance}")


if __name__ == "__main__":
    main()
