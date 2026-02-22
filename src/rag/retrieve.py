from __future__ import annotations

from typing import Dict, Any, List, Optional
import re
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from .index_build import load_jsonl, tokenize_for_bm25


DOCID_RE = re.compile(r"\bX\d{11}\b", re.IGNORECASE)


def extract_doc_id(query: str) -> Optional[str]:
    m = DOCID_RE.search(query or "")
    return m.group(0).upper() if m else None


def _norm_docid(x: Any) -> str:
    return str(x or "").strip().upper()


def load_rag_artifacts(cfg: Dict[str, Any]):
    chunks = load_jsonl(cfg["output"]["chunks_file"])
    emb = np.load(cfg["output"]["embeddings_file"])
    with open(cfg["output"]["bm25_file"], "rb") as f:
        bm25: BM25Okapi = pickle.load(f)
    index = faiss.read_index(cfg["output"]["faiss_file"])
    model = SentenceTransformer(cfg["embeddings"]["model_name"])
    return chunks, emb, bm25, index, model


def retrieve(
    cfg: Dict[str, Any],
    query: str,
    chunks: List[Dict[str, Any]],
    bm25: BM25Okapi,
    faiss_index,
    model,
) -> List[Dict[str, Any]]:
    q = (query or "").strip()

    bm25_k = int(cfg["retrieval"]["bm25_top_k"])
    faiss_k = int(cfg["retrieval"]["faiss_top_k"])
    final_k = int(cfg["retrieval"]["final_top_k"])

    # -------------------------
    # ✅ DOC-ID ROUTING
    # -------------------------
    doc_id = extract_doc_id(q)
    if doc_id:
        doc_chunks = [
            dict(c) for c in chunks
            if _norm_docid(c.get("doc_id")) == doc_id
        ]
        if not doc_chunks:
            return []

        # Prefer totals section first (if your new chunker adds "section")
        doc_chunks.sort(
            key=lambda x: (
                0 if x.get("section") == "totals" else
                1 if x.get("section") == "header" else
                2,  # items/unknown last
                int(x.get("chunk_id", 0))
            )
        )

        for c in doc_chunks:
            c["score"] = 999.0

        return doc_chunks[:final_k]

    # -------------------------
    # Normal global retrieval
    # -------------------------
    tok_q = tokenize_for_bm25(q)
    bm25_scores = bm25.get_scores(tok_q)
    bm25_top = np.argsort(bm25_scores)[::-1][:bm25_k].tolist()

    q_emb = model.encode(
        [q],
        convert_to_numpy=True,
        normalize_embeddings=bool(cfg["embeddings"].get("normalize", True)),
    ).astype(np.float32)

    scores, ids = faiss_index.search(q_emb, faiss_k)
    faiss_ids = ids[0].tolist()
    faiss_scores = scores[0].tolist()

    cand: Dict[int, float] = {}

    for idx in bm25_top:
        cand[int(idx)] = cand.get(int(idx), 0.0) + float(bm25_scores[int(idx)])

    for idx, sc in zip(faiss_ids, faiss_scores):
        if idx == -1:
            continue
        cand[int(idx)] = cand.get(int(idx), 0.0) + float(sc) * 10.0

    ranked = sorted(cand.items(), key=lambda x: x[1], reverse=True)[:final_k]

    results: List[Dict[str, Any]] = []
    for idx, score in ranked:
        c = dict(chunks[idx])
        c["score"] = float(score)
        results.append(c)

    # ✅ Boost totals chunks when the query is about totals
    ql = q.lower()
    if any(k in ql for k in ["total", "amount due", "rounded", "payable", "balance due"]):
        for r in results:
            if r.get("section") == "totals":
                r["score"] += 5.0
        results.sort(key=lambda x: x["score"], reverse=True)

    return results