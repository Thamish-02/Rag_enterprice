"""
Simple PDF loader: extracts text per page and yields documents with metadata.
"""

from pathlib import Path
from typing import Iterator, Dict
import PyPDF2

def load_pdf(path: str) -> Iterator[Dict]:
    """
    Yield dicts: {"source": str, "doc_id": str, "page_no": int, "text": str}
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    reader = PyPDF2.PdfReader(str(p))
    doc_id = p.name
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        yield {
            "source": str(p),
            "doc_id": doc_id,
            "page_no": i + 1,
            "text": text.strip()
        }

def load_folder(folder: str) -> Iterator[Dict]:
    p = Path(folder)
    for f in sorted(p.glob("*.pdf")):
        yield from load_pdf(str(f))
