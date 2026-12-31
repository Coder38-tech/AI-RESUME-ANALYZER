import re
import pymupdf

from app.core.config import settings
from app.core.exceptions import (
    EmptyPDFError,
    InvalidPDFError,
    PDFSizeLimitError,
)


def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def extract_text_from_bytes(pdf_bytes: bytes) -> str:
    if not pdf_bytes:
        raise InvalidPDFError("Uploaded file is empty.")

    max_bytes = settings.max_pdf_size_mb * 1024 * 1024
    if len(pdf_bytes) > max_bytes:
        raise PDFSizeLimitError(
            f"PDF exceeds the {settings.max_pdf_size_mb} MB size limit."
        )

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError(f"Could not read PDF file: {exc}") from exc

    try:
        pages = []
        for page in doc:
            pages.append(page.get_text("text"))
        raw_text = "\n\n".join(pages)
    finally:
        doc.close()

    cleaned = clean_text(raw_text)
    if len(cleaned) < settings.min_extracted_chars:
        raise EmptyPDFError(
            "No sufficient readable text found. The PDF may be scanned or image-based."
        )

    return cleaned


def extract_text_from_path(file_path: str) -> str:
    try:
        with open(file_path, "rb") as f:
            pdf_bytes = f.read()
    except OSError as exc:
        raise InvalidPDFError(f"Could not open file at {file_path}: {exc}") from exc

    return extract_text_from_bytes(pdf_bytes)