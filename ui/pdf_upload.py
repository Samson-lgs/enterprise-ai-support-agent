"""Build a page-aware request for the existing retrieval service."""
import re
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


def pdf_documents(name: str, data: bytes) -> list[dict[str, str]]:
    """Extract a small trusted text PDF, preserving original page numbers."""
    if not re.fullmatch(r"[\w][\w .()-]{0,245}\.pdf", name, re.IGNORECASE):
        raise ValueError("Use a simple filename ending in .pdf")
    if len(data) > 5 * 1024 * 1024 or not data.startswith(b"%PDF-"):
        raise ValueError("Choose a PDF up to 5 MB.")
    docs = []
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted or not 1 <= len(reader.pages) <= 20:
            raise ValueError("Choose an unlocked PDF with 1 to 20 pages.")
        for number, page in enumerate(reader.pages, 1):
            body = (page.extract_text() or "").strip()
            if len(body) > 100_000:
                raise ValueError("A page exceeds 100,000 characters.")
            if body:
                docs.append({"source_filename": name, "section": f"Page {number}", "content": body})
    except (PdfReadError, KeyError, IndexError, TypeError) as exc:
        raise ValueError("Cannot read this PDF.") from exc
    if not docs:
        raise ValueError("No selectable text found. Scans need OCR first.")
    return docs

