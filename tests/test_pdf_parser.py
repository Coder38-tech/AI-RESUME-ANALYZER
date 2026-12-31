import pytest
from app.core.exceptions import EmptyPDFError, InvalidPDFError
from app.services.pdf_parser import clean_text, extract_text_from_bytes


def test_clean_text_normalizes_whitespace():
    raw = "Python    Developer\r\n\r\n\r\n   SQL\t\tJava  "
    expected = "Python Developer\n\nSQL Java"
    assert clean_text(raw) == expected


def test_empty_bytes_raises_invalid_pdf():
    with pytest.raises(InvalidPDFError):
        extract_text_from_bytes(b"")


def test_corrupt_bytes_raises_invalid_pdf():
    with pytest.raises(InvalidPDFError):
        extract_text_from_bytes(b"not a real pdf")