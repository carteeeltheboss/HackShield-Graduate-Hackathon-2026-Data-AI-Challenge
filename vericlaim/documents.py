"""Extract small, inspectable claims facts from text, PDFs and OCR."""

import csv
import io
import os
import re
import shutil
import subprocess
import tempfile
from datetime import date, datetime
from pathlib import Path

from PIL import Image, ImageOps


def read_date(value):
    if not isinstance(value, str):
        return None
    for pattern in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(value.strip(), pattern).date().isoformat()
        except ValueError:
            pass
    return None


def read_amount(value):
    if isinstance(value, bool):
        return None
    text = str(value).replace(" ", "").replace(" ", "").replace("€", "").strip()
    if "," in text and "." in text:
        text = text.replace(",", "") if text.rfind(".") > text.rfind(",") else text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", "") if len(text.rsplit(",", 1)[1]) == 3 else text.replace(",", ".")
    try:
        number = float(text)
        return number if 0 <= number <= 10_000_000 else None
    except ValueError:
        return None


def clean_image(content):
    with Image.open(io.BytesIO(content)) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError("Image exceeds 25 megapixels")
        return ImageOps.exif_transpose(source).convert("RGB")


def ocr_words(image, *, psm=11):
    executable = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
    if not executable and Path("C:/Program Files/Tesseract-OCR/tesseract.exe").is_file():
        executable = "C:/Program Files/Tesseract-OCR/tesseract.exe"
    if not executable:
        raise RuntimeError("Tesseract is unavailable. Set TESSERACT_CMD or add it to PATH.")
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        image.save(path)
        result = subprocess.run([executable, path, "stdout", "--psm", str(psm), "-l",
                                 os.getenv("VERICLAIM_OCR_LANG", "eng"), "tsv"],
                                capture_output=True, timeout=25, check=True, encoding="utf-8", errors="replace")
        return [row for row in csv.DictReader(io.StringIO(result.stdout), delimiter="\t", quoting=csv.QUOTE_NONE)
                if row.get("text", "").strip() and float(row.get("conf", -1)) >= 0]
    finally:
        Path(path).unlink(missing_ok=True)


def image_text(image):
    lines = {}
    words = ocr_words(image)
    for row in words:
        line = tuple(row[field] for field in ("page_num", "block_num", "par_num", "line_num"))
        lines.setdefault(line, []).append(row["text"])
    confidence = sum(float(row["conf"]) for row in words) / (100 * len(words)) if words else 0
    return "\n".join(" ".join(line) for line in lines.values()), confidence


def document_pages(name, content):
    suffix = Path(name).suffix.lower()
    if suffix == ".txt":
        return [(1, content.decode("utf-8-sig"), 1.0)]
    if suffix == ".pdf":
        from pypdf import PdfReader

        pdf = PdfReader(io.BytesIO(content))
        if len(pdf.pages) > 12:
            raise ValueError("PDF exceeds 12 pages")
        pages = []
        scan_pages = []
        for index, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if not text.strip() or (len(text.strip()) < 80 and page.images and not extract_fields(text)):
                scan_pages.append(index)
            pages.append((index + 1, text, 1.0))
        if scan_pages:
            import pymupdf

            with pymupdf.open(stream=content, filetype="pdf") as scan:
                for index in scan_pages:
                    rect = scan[index].rect
                    if rect.width * rect.height * (150 / 72) ** 2 > 12_000_000:
                        raise ValueError("Rendered PDF page exceeds 12 megapixels")
                    bitmap = scan[index].get_pixmap(dpi=150)
                    text, confidence = image_text(Image.frombytes("RGB", (bitmap.width, bitmap.height), bitmap.samples))
                    pages[index] = (index + 1, text, confidence)
        return pages
    return [(1, *image_text(clean_image(content)))]


def extract_fields(text):
    patterns = {
        "amount_eur": r"(?im)^[ \t]*(?:montant[ \t]+total(?:[ \t]+TTC)?|(?:(?:estimate|estimated|grand)[ \t]+)?total(?:[ \t]+(?:amount|TTC))?|repair[ \t]+amount)[ \t]*[:=]?[ \t]*€?[ \t]*([−-]?[0-9][0-9., \u00a0]*)[ \t]*(?:EUR|€)?",
        "estimate_date": r"(?im)^\s*(?:date du devis|estimate date|quote date)\s*[:=-]?\s*([^\n]+)",
        "incident_date": r"(?im)^\s*(?:date du sinistre|incident date|accident date)\s*[:=-]?\s*([^\n]+)",
        "vehicle": r"(?im)^\s*(?:v[ée]hicule|vehicle)\s*[:=-]\s*([^\n]+)",
        "zone": r"(?im)^\s*(?:zone|damage area)\s*[:=-]\s*([^\n]+)",
        "circumstances": r"(?im)^\s*(?:circonstances|description|circumstances)\s*[:=-]\s*([^\n]+)",
        "reference": r"(?im)^\s*(?:r[ée]f[ée]rence|reference)\s*[:=-]\s*([^\n]+)",
    }
    fields = {}
    for key, pattern in patterns.items():
        if key == "amount_eur":
            totals = set()
            for match in re.finditer(pattern, text):
                line = text[match.start():].splitlines()[0]
                if not re.search(r"\b(?:USD|GBP|CAD|CHF|AUD)\b|[$£]", line, re.I):
                    amount = read_amount(match[1].replace("−", "-"))
                    if amount is not None:
                        totals.add(amount)
            if len(totals) == 1:
                fields[key] = totals.pop()
            elif totals:
                fields["conflicting_amounts_eur"] = sorted(totals)
            continue
        match = re.search(pattern, text)
        if match:
            value = match[1].strip()[:300]
            if key.endswith("_date"):
                value = read_date(value)
            if value is not None:
                fields[key] = value
    return fields
