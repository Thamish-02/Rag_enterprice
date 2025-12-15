"""
Chunk text into overlapping chunks with simple sentence-splitting fallback.
Configurable chunk_size (chars) and overlap (chars).
"""

import re
from typing import List, Dict, Iterator

_SENTENCE_SPLIT_RE = re.compile(r'(?<=[\.\?\!])\s+')

def split_sentences(text: str) -> List[str]:
    text = text.replace("\n", " ").strip()
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not parts:
        return [text]
    return parts

def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 200) -> List[str]:
    """
    chunk_size and overlap are approximate char counts (not tokens).
    Returns list of chunk strings with overlap preserved.
    """
    if len(text) <= chunk_size:
        return [text]
    sentences = split_sentences(text)
    chunks = []
    cur = ""
    for s in sentences:
        if len(cur) + len(s) + 1 <= chunk_size:
            cur = (cur + " " + s).strip()
        else:
            if cur:
                chunks.append(cur)
            # if one sentence is longer than chunk_size, hard-split it
            if len(s) > chunk_size:
                for i in range(0, len(s), chunk_size - overlap):
                    part = s[i:i + chunk_size]
                    chunks.append(part)
                cur = ""
            else:
                cur = s
    if cur:
        chunks.append(cur)
    # apply overlap by merging neighboring chunks with overlap chars if needed
    if overlap <= 0:
        return chunks
    merged = []
    for i, c in enumerate(chunks):
        if i == 0:
            merged.append(c)
        else:
            prev = merged[-1]
            if len(prev) > overlap:
                # keep overlap chars from end of prev
                ov = prev[-overlap:]
                merged[-1] = prev  # no change to prev text stored
                merged.append(ov + " " + c)
            else:
                merged.append(prev + " " + c)
    return merged

def doc_to_chunks(doc: Dict, chunk_size:int=2000, overlap:int=200) -> Iterator[Dict]:
    """
    Yield chunk dicts with provenance metadata.
    """
    text = doc.get("text","")
    for idx, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
        yield {
            "source": doc["source"],
            "doc_id": doc["doc_id"],
            "page_no": doc.get("page_no"),
            "chunk_id": f"{doc['doc_id']}::p{doc.get('page_no') or 0}::c{idx}",
            "text": chunk
        }
