from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import re

def _clean_token(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()

def _is_amount(s: str) -> bool:
    s = s.strip()
    # matches 193.00, 1,293.50, 193,00 etc.
    return bool(re.match(r"^[\$\€\£]?\s*\d{1,3}(?:[,\s]\d{3})*(?:[.,]\d{2})\s*$", s))

def _normalize_amount(s: str) -> str:
    s = s.strip()
    s = s.replace(" ", "")
    # convert 193,00 -> 193.00 when comma seems decimal
    if re.match(r"^\d+[,\d]*,\d{2}$", s) and s.count(".") == 0:
        s = s.replace(",", ".")
    # drop currency symbols
    s = re.sub(r"^[\$\€\£]", "", s)
    return s

def _find_best_amount(words: List[str], keywords: List[str]) -> Optional[str]:
    """
    Look for keyword near an amount. Cheap baseline:
    - scan words for keyword, then search window around it for an amount
    """
    lower = [w.lower() for w in words]
    for i, w in enumerate(lower):
        if any(k in w for k in keywords):
            # search nearby window
            for j in range(i, min(i + 15, len(words))):
                if _is_amount(words[j]):
                    return _normalize_amount(words[j])
            for j in range(max(0, i - 15), i):
                if _is_amount(words[j]):
                    return _normalize_amount(words[j])

    # fallback: last strong amount in doc
    candidates = [_normalize_amount(w) for w in words if _is_amount(w)]
    return candidates[-1] if candidates else None

def _find_date(text: str) -> Optional[str]:
    """
    Regex based. Accepts multiple formats:
      12/01/2020, 12-01-2020, 2020-01-12, 12.01.20 etc.
    """
    patterns = [
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
        r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(0)
    return None

def _take_header_company(words: List[str], top_k_lines: int = 4) -> Optional[str]:
    """
    Very rough: company name usually near top.
    We approximate by taking first N words until we hit invoice keywords.
    """
    stop_words = {"tax", "invoice", "receipt", "date"}
    out = []
    for w in words[:80]:
        lw = w.lower()
        if lw in stop_words:
            break
        # ignore tiny junk
        if len(w) <= 1:
            continue
        out.append(w)
        if len(out) >= 12:
            break
    if not out:
        return None
    return " ".join(out)

def _find_address(text: str) -> Optional[str]:
    """
    Heuristic: addresses have street-like tokens, numbers, commas.
    We try to pull a mid-size chunk containing 'jalan', 'road', 'street', 'st', 'ave', etc.
    """
    addr_markers = ["address", "jalan", "road", "street", "st", "ave", "blvd", "lane", "ln", "rd"]
    tl = text.lower()
    for m in addr_markers:
        idx = tl.find(m)
        if idx != -1:
            # take a chunk around marker
            start = max(0, idx - 40)
            end = min(len(text), idx + 180)
            chunk = text[start:end].strip()
            return re.sub(r"\s+", " ", chunk)
    return None

def extract_fields_baseline(ocr_doc: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Optional[str]]:
    words = ocr_doc.get("words", [])
    conf = ocr_doc.get("conf", [])
    min_conf = float(cfg["baseline"].get("min_conf_for_use", 30))

    # Filter low-confidence words (optional)
    if conf and len(conf) == len(words):
        filtered = [(w, c) for w, c in zip(words, conf) if (c < 0 or c >= min_conf)]
        words = [w for w, _ in filtered]

    full_text = ocr_doc.get("full_text", " ".join(words))

    total = _find_best_amount(words, cfg["baseline"].get("total_keywords", ["total"]))
    date = _find_date(full_text)
    company = _take_header_company(words, top_k_lines=int(cfg["baseline"].get("company_top_k_lines", 4)))
    address = _find_address(full_text)

    return {
        "company": company,
        "date": date,
        "address": address,
        "total": total,
    }
