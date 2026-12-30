"""Download and validate source PDFs for the Khmer RAG system."""

import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime, timezone

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"
MANIFEST = DATA / "processed" / "download-manifest.json"


def validate_pdf(path):
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError("Invalid PDF signature")

    with pymupdf.open(path) as document:
        if not document.is_pdf or document.page_count == 0:
            raise ValueError("Invalid or empty PDF")

        if document.needs_pass:
            raise ValueError("Password-protected PDF")

        return document.page_count


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(source):
    path = PDF_DIR / f"{source['id']}.pdf"
    temporary = path.with_suffix(".pdf.part")

    try:
        if path.exists():
            try:
                pages = validate_pdf(path)
                status = "cached"
            except Exception:
                status = "invalid"
        else:
            status = "missing"

        if status != "cached":
            request = Request(
                source["download_url"],
                headers={"User-Agent": "Khmer-RAG/1.0"}
            )

            with urlopen(request, timeout=120) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)

            pages = validate_pdf(temporary)
            temporary.replace(path)
            status = "downloaded"

        return {
            "document_id": source["id"],
            "title": source["title"],
            "source_url": source["url"],
            "download_url": source["download_url"],
            "file": str(path.relative_to(ROOT)),
            "pages": pages,
            "size_bytes": path.stat().st_size,
            "sha256": checksum(path),
            "status": status,
        }

    except Exception as error:
        return {
            "document_id": source["id"],
            "status": "failed",
            "error": str(error),
        }

    finally:
        temporary.unlink(missing_ok=True)


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    sources = json.loads(
        (DATA / "sources.json").read_text(encoding="utf-8")
    )

    results = []

    for source in sources:
        print(f"\nProcessing: {source['title']}", flush=True)
        result = download(source)
        results.append(result)

        if result["status"] == "failed":
            print("FAILED:", result["error"])
        else:
            print("Status:", result["status"])
            print("Pages:", result["pages"])
            print("SHA-256:", result["sha256"])

    successful = sum(
        r["status"] != "failed" for r in results
    )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(sources),
        "successful": successful,
        "failed": len(sources) - successful,
        "documents": results,
    }

    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\nSUCCESSFUL: {successful}/{len(sources)}")
    print(f"Manifest: {MANIFEST.relative_to(ROOT)}")

    return 0 if successful == len(sources) else 1


if __name__ == "__main__":
    raise SystemExit(main())
