from __future__ import annotations
from typing import Dict, Any, List
import re

def clean_text(s: str) -> str:
    s = s or ""
    s = s.replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def words_to_text(words: List[str]) -> str:
    # Simple reconstruction. You can later improve using line grouping.
    return clean_text(" ".join(words or []))

def chunk_by_words(text: str, chunk_size: int, overlap: int) -> List[str]:
    toks = text.split()
    if not toks:
        return []
    chunks = []
    start = 0
    while start < len(toks):
        end = min(start + chunk_size, len(toks))
        chunk = " ".join(toks[start:end])
        chunks.append(chunk)
        if end == len(toks):
            break
        start = max(0, end - overlap)
    return chunks

def build_chunks_for_doc(ocr: Dict[str, Any], chunk_size: int, overlap: int, max_chunks: int) -> List[Dict[str, Any]]:
    doc_id = ocr.get("doc_id", "unknown")
    words = ocr.get("words", [])
    full_text = ocr.get("full_text") or words_to_text(words)
    full_text = clean_text(full_text)

    chunk_texts = chunk_by_words(full_text, chunk_size, overlap)[:max_chunks]
    out = []
    for i, ct in enumerate(chunk_texts):
        out.append({
            "doc_id": doc_id,
            "chunk_id": i,
            "text": ct,
            # keep useful traceability
            "image_path": ocr.get("image_path"),
            "width": ocr.get("width"),
            "height": ocr.get("height"),
        })
    return out
