from __future__ import annotations
from typing import Dict, Any, List, Tuple
from pathlib import Path
import json
import pickle
import numpy as np
from tqdm import tqdm

from rank_bm25 import BM25Okapi
import faiss
from sentence_transformers import SentenceTransformer

# from .chunking import build_chunks_for_doc, clean_text
from .chunking import clean_text
from .chunking_layout import build_section_chunks_for_doc

def iter_ocr_json_files(ocr_root: str) -> List[Path]:
    root = Path(ocr_root)
    return sorted(root.rglob("*.json"))

def load_json(p: Path) -> Dict[str, Any]:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path: str, obj: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def save_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def tokenize_for_bm25(text: str) -> List[str]:
    # simple tokenization
    text = clean_text(text).lower()
    return text.split()

def build_all_chunks(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    files = iter_ocr_json_files(cfg["dataset"]["ocr_root"])

    max_section_chars = int(cfg["chunking"].get("max_section_chars", 900))
    min_conf = float(cfg["chunking"].get("min_conf", 0.0))

    chunks: List[Dict[str, Any]] = []
    for p in tqdm(files, desc="Chunking OCR (layout-aware)"):
        ocr = load_json(p)

        rel = str(p).replace("\\", "/")
        split = "train" if "/train/" in rel else ("test" if "/test/" in rel else "unknown")

        doc_chunks = build_section_chunks_for_doc(
            ocr,
            max_section_chars=max_section_chars,
            min_conf=min_conf,
        )

        for c in doc_chunks:
            c["split"] = split
            c["ocr_json"] = str(p)

        chunks.extend(doc_chunks)

    return chunks

def build_bm25(chunks: List[Dict[str, Any]]) -> Tuple[BM25Okapi, List[List[str]]]:
    tokenized = [tokenize_for_bm25(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    return bm25, tokenized

def build_embeddings(cfg: Dict[str, Any], chunks: List[Dict[str, Any]]) -> np.ndarray:
    model_name = cfg["embeddings"]["model_name"]
    batch_size = int(cfg["embeddings"].get("batch_size", 64))
    normalize = bool(cfg["embeddings"].get("normalize", True))

    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=normalize)
    return emb.astype(np.float32)

def build_faiss_index(emb: np.ndarray) -> faiss.Index:
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity if embeddings normalized
    index.add(emb)
    return index

def save_artifacts(cfg: Dict[str, Any], chunks: List[Dict[str, Any]], bm25: BM25Okapi, emb: np.ndarray, faiss_index: faiss.Index) -> None:
    out_dir = Path(cfg["output"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks_file = cfg["output"]["chunks_file"]
    meta_file = cfg["output"]["meta_file"]
    bm25_file = cfg["output"]["bm25_file"]
    faiss_file = cfg["output"]["faiss_file"]
    emb_file = cfg["output"]["embeddings_file"]

    save_jsonl(chunks_file, chunks)
    np.save(emb_file, emb)

    with open(bm25_file, "wb") as f:
        pickle.dump(bm25, f)

    faiss.write_index(faiss_index, faiss_file)

    meta = {
        "num_chunks": len(chunks),
        "emb_dim": int(emb.shape[1]),
        "embedding_model": cfg["embeddings"]["model_name"],
        "chunking": cfg["chunking"],
        "retrieval": cfg["retrieval"],
    }
    save_json(meta_file, meta)

def build_index(cfg: Dict[str, Any]) -> None:
    chunks = build_all_chunks(cfg)
    bm25, _ = build_bm25(chunks)
    emb = build_embeddings(cfg, chunks)
    faiss_index = build_faiss_index(emb)
    save_artifacts(cfg, chunks, bm25, emb, faiss_index)
