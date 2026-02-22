from __future__ import annotations
from typing import Dict, Any, List, Optional
import re

AMOUNT_RE = re.compile(r"\b\d{1,3}(?:[,\s]\d{3})*(?:[.,]\d{2})\b")

# payment / change contexts (never a "total")
PAYMENT_CTX = ["payment", "cash", "change", "received", "tender", "paid"]

# subtotal contexts (never a "total")
SUBTOTAL_CTX = ["subtotal", "subtoiat", "subto", "sub total"]

# item count traps (Total Items = 1.00, Total Qty = 1.00)
COUNT_TRAPS = ["total items", "total qty", "qty", "items"]

TOTAL_ANCHORS = [
    "totalamtrounded",
    "total amt rounded",
    "amtrounded",
    "rounded",
    "total incl",
    "total inclusive",
    "inclusive",
    "incl.6%",
    "incl.",
    "incl,",
    "incl",
    "total excl",
    "totalexcl",
    "excl",
    "total amount",
    "grand total",
    "amount due",
    "balance due",
    "total",
]

def format_citation(c: Dict[str, Any]) -> str:
    return f"[{c['doc_id']}#{c['chunk_id']}]"

def _normalize_amount_str(s: str) -> str:
    s = (s or "").strip().replace(" ", "")
    if re.match(r"^\d+[,\d]*,\d{2}$", s) and "." not in s:
        s = s.replace(",", ".")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s

def _amounts_with_spans(text: str):
    return [(m.group(0), m.start(), m.end()) for m in AMOUNT_RE.finditer(text)]

def _near_ctx(text: str, start: int, end: int, keywords: List[str], radius: int = 40) -> bool:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    window = text[lo:hi].lower()
    return any(k in window for k in keywords)

def _extract_total_from_text(text: str) -> Optional[str]:
    """
    Very practical receipt-total extraction:

    1) If TotalAmtRounded / rounded exists -> pick nearest amount around that anchor
       BUT:
        - skip amounts near subtotal words
        - skip amounts near payment/change/cash words

    2) Else use other anchors similarly.
    3) Fallback: pick largest amount not near subtotal or payment contexts.
    """
    if not text:
        return None

    low = text.lower()
    amts = _amounts_with_spans(text)
    if not amts:
        return None

    # Find the strongest anchor present
    for anchor in TOTAL_ANCHORS:
        pos = low.find(anchor)
        if pos == -1:
            continue

        # Avoid "total items/qty" traps for weak 'total'
        if anchor == "total":
            local = low[pos: min(len(low), pos + 90)]
            if any(t in local for t in COUNT_TRAPS):
                continue

        # Search around anchor
        win_left = max(0, pos - 140)
        win_right = min(len(text), pos + 200)

        best = None
        best_dist = float("inf")

        for a, s, e in amts:
            if s < win_left or e > win_right:
                continue

            na = _normalize_amount_str(a)
            try:
                val = float(na)
            except Exception:
                continue

            # skip tiny traps
            if val <= 1.0:
                continue

            # HARD SKIPS
            if _near_ctx(text, s, e, SUBTOTAL_CTX, radius=45):
                continue
            if _near_ctx(text, s, e, PAYMENT_CTX, radius=45):
                continue

            # Prefer closest to anchor
            dist = abs(s - pos)

            # Small preference for amounts BEFORE the anchor for rounded totals (common pattern)
            if "rounded" in anchor and s < pos:
                dist -= 10

            if dist < best_dist:
                best_dist = dist
                best = na

        if best:
            return best

    # Fallback: choose largest amount that is NOT subtotal/payment
    candidates = []
    for a, s, e in amts:
        na = _normalize_amount_str(a)
        try:
            val = float(na)
        except Exception:
            continue
        if val <= 1.0:
            continue
        if _near_ctx(text, s, e, SUBTOTAL_CTX, radius=45):
            continue
        if _near_ctx(text, s, e, PAYMENT_CTX, radius=45):
            continue
        candidates.append((val, na))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[-1][1]

    # Last fallback: last amount
    return _normalize_amount_str(amts[-1][0])

def try_answer_structured(query: str, evidence: List[Dict[str, Any]]) -> Optional[str]:
    q = (query or "").lower()
    text_all = "\n".join([e.get("text", "") for e in evidence])

    if "date" in q:
        m = re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text_all)
        if m:
            return f"Date: {m.group(0)}"

    if "total" in q or "amount" in q:
        total = _extract_total_from_text(text_all)
        if total:
            return f"Total: {total}"

    if "company" in q or "merchant" in q or "store" in q:
        first = (evidence[0].get("text", "")).split()[:10]
        if first:
            return "Company (best guess): " + " ".join(first)

    return None

def answer_with_citations(query: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not evidence:
        return {"answer": "I couldn't find relevant evidence in the indexed receipts.", "citations": [], "evidence": []}

    structured = try_answer_structured(query, evidence)
    if structured:
        cites = [format_citation(evidence[0])]
        return {"answer": structured, "citations": cites, "evidence": evidence}

    cites = [format_citation(e) for e in evidence[:3]]
    answer = "Top relevant evidence chunks:\n" + "\n".join(
        [f"- {format_citation(e)} {e.get('text','')[:160]}..." for e in evidence[:3]]
    )
    return {"answer": answer, "citations": cites, "evidence": evidence}
