import argparse
import json
import re
import unicodedata
from pathlib import Path

import pymupdf
from PIL import Image
from tesserocr import PyTessBaseAPI, PSM


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OCR_MODEL = ROOT / ".venv/khmer-ocr/best"


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def assess_text(text):
    chars = [c for c in text if not c.isspace()]
    khmer = len(re.findall(r"[\u1780-\u17ff]", text))
    private = len(re.findall(r"[\ue000-\uf8ff]", text))
    replacement = text.count("\ufffd")

    ratio = khmer / max(len(chars), 1)

    usable = (
        len(chars) >= 30
        and khmer >= 30
        and ratio >= 0.30
        and private == 0
        and replacement == 0
    )

    return {
        "characters": len(chars),
        "khmer_characters": khmer,
        "khmer_ratio": round(ratio, 4),
        "private_use_characters": private,
        "replacement_characters": replacement,
        "candidate_usable": usable,
    }


def extract_ocr(page, engine, dpi):
    pix = page.get_pixmap(
        dpi=dpi,
        colorspace=pymupdf.csRGB,
        alpha=False
    )

    image = Image.frombytes(
        "RGB",
        (pix.width, pix.height),
        pix.samples
    )

    engine.SetImage(image)
    engine.SetSourceResolution(dpi)

    text = normalize(engine.GetUTF8Text())
    confidence = engine.MeanTextConf()

    return text, confidence


def process_page(page, source, engine, dpi, force_ocr):
    embedded = normalize(page.get_text(sort=True))
    embedded_quality = assess_text(embedded)

    confidence = None

    if embedded_quality["candidate_usable"] and not force_ocr:
        text = embedded
        method = "embedded"
    else:
        text, confidence = extract_ocr(page, engine, dpi)
        method = "ocr"

    quality = assess_text(text)

    flags = []

    if not quality["candidate_usable"]:
        flags.append("insufficient_or_suspicious_text")

    if confidence is not None and confidence < 75:
        flags.append("low_ocr_confidence")

    if method == "ocr":
        flags.append("ocr_unverified")

    return {
        "document_id": source["id"],
        "document_title": source["title"],
        "source_url": source["url"],
        "pdf_page": page.number + 1,
        "extraction_method": method,
        "ocr_confidence": confidence,
        "embedded_quality": embedded_quality,
        "quality": quality,
        "quality_flags": flags,
        "review_status": "unreviewed",
        "text": text,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source")
    parser.add_argument("--pages", nargs="+", type=int)
    parser.add_argument("--force-ocr", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--output",
        default="data/processed/pages.jsonl"
    )
    args = parser.parse_args()

    sources = json.loads(
        (DATA / "sources.json").read_text(encoding="utf-8")
    )

    if args.source:
        sources = [
            s for s in sources if s["id"] == args.source
        ]

    if not sources:
        parser.error("No matching source")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    failed = 0

    with PyTessBaseAPI(
        path=str(OCR_MODEL),
        lang="khm",
        psm=PSM.SINGLE_COLUMN
    ) as engine, output.open("w", encoding="utf-8") as writer:

        for source in sources:
            path = DATA / "pdfs" / f"{source['id']}.pdf"

            with pymupdf.open(path) as pdf:
                pages = args.pages or range(1, len(pdf) + 1)

                for number in pages:
                    total += 1

                    try:
                        if not 1 <= number <= len(pdf):
                            raise ValueError("Invalid page number")

                        record = process_page(
                            pdf[number - 1],
                            source,
                            engine,
                            args.dpi,
                            args.force_ocr
                        )

                        print(
                            source["id"],
                            f"P{number}",
                            record["extraction_method"],
                            f"chars={record['quality']['characters']}",
                            f"confidence={record['ocr_confidence']}",
                            flush=True
                        )

                    except Exception as exc:
                        failed += 1
                        record = {
                            "document_id": source["id"],
                            "pdf_page": number,
                            "extraction_method": "failed",
                            "review_status": "failed",
                            "error": str(exc),
                            "text": ""
                        }
                        print("FAILED:", number, exc)

                    writer.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    writer.flush()

    print("\nTotal pages:", total)
    print("Successful:", total - failed)
    print("Failed:", failed)
    print("Output:", output)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
