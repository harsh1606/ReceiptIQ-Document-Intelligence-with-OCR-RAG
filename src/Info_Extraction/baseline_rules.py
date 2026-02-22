from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import re
import math

# -----------------------------
# Helpers: normalization / regex
# -----------------------------

_AMOUNT_RE = re.compile(r"^[\$\€\£]?\s*\d{1,3}(?:[,\s]\d{3})*(?:[.,]\d{2})\s*$")

def _is_amount(s: str) -> bool:
    return bool(_AMOUNT_RE.match((s or "").strip()))

def _normalize_amount(s: str) -> str:
    s = (s or "").strip().replace(" ", "")
    s = re.sub(r"^[\$\€\£]", "", s)  # drop currency symbol
    # decimal comma -> dot (193,00 -> 193.00) if no dot present
    if re.match(r"^\d+[,\d]*,\d{2}$", s) and "." not in s:
        s = s.replace(",", ".")
    # remove thousand separators like 1,234.56 -> 1234.56
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s

def _find_date(text: str) -> Optional[str]:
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

def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def _token_is_noise(t: str) -> bool:
    t = (t or "").strip()
    if not t:
        return True
    # tokens like "<i>", "***", etc.
    if re.fullmatch(r"[\W_]+", t):
        return True
    return False

def _clean_company_line(s: str) -> str:
    # remove common leading junk seen in your OCR (names etc.) if present
    s = _norm_ws(s)
    # strip leading 1-3 lowercase tokens (often "tan woon yann", "tan chay yee")
    parts = s.split()
    while len(parts) >= 2 and parts[0].islower() and parts[1].islower():
        parts = parts[1:]
        if len(parts) >= 1 and parts[0].islower():
            continue
        break
    return " ".join(parts)

# -----------------------------------
# Step 1: Build (token, bbox) records
# -----------------------------------

def _extract_tokens(ocr_doc: Dict[str, Any], min_conf: float) -> List[Dict[str, Any]]:
    words = ocr_doc.get("words", []) or []
    confs = ocr_doc.get("conf", []) or []
    bboxes = ocr_doc.get("bboxes_px", []) or []

    tokens: List[Dict[str, Any]] = []
    n = min(len(words), len(bboxes), len(confs) if confs else len(words))

    for i in range(n):
        w = str(words[i]).strip()
        if not w or _token_is_noise(w):
            continue

        c = confs[i] if confs else -1.0
        try:
            c = float(c)
        except Exception:
            c = -1.0

        if c >= 0 and c < min_conf:
            continue

        x0, y0, x1, y1 = bboxes[i]
        # basic sanity
        if x1 <= x0 or y1 <= y0:
            continue

        tokens.append({
            "text": w,
            "conf": c,
            "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
            "xc": (x0 + x1) / 2.0,
            "yc": (y0 + y1) / 2.0,
            "h": (y1 - y0),
        })

    return tokens

# ---------------------------------------
# Step 2: Group tokens into lines by bbox
# ---------------------------------------

def _group_tokens_into_lines(tokens: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """
    Simple y-clustering:
    - sort by y-center
    - put token into an existing line if y-center is close to that line's y-center
    - otherwise start a new line
    """
    if not tokens:
        return []

    # sort by y center
    toks = sorted(tokens, key=lambda t: t["yc"])

    # dynamic threshold based on median token height
    heights = sorted(t["h"] for t in toks)
    med_h = heights[len(heights) // 2] if heights else 12
    y_thresh = max(8.0, 0.6 * float(med_h))  # tuneable

    lines: List[Dict[str, Any]] = []  # each line stores yc + tokens
    for t in toks:
        placed = False
        for line in lines:
            if abs(t["yc"] - line["yc"]) <= y_thresh:
                line["tokens"].append(t)
                # update running yc
                line["yc"] = sum(x["yc"] for x in line["tokens"]) / len(line["tokens"])
                placed = True
                break
        if not placed:
            lines.append({"yc": t["yc"], "tokens": [t]})

    # sort tokens within each line by x0
    out_lines: List[List[Dict[str, Any]]] = []
    for line in sorted(lines, key=lambda l: l["yc"]):
        toks_line = sorted(line["tokens"], key=lambda t: t["x0"])
        out_lines.append(toks_line)

    return out_lines

def _line_text(line_tokens: List[Dict[str, Any]]) -> str:
    return _norm_ws(" ".join(t["text"] for t in line_tokens))

def _line_bbox(line_tokens: List[Dict[str, Any]]) -> Tuple[int, int, int, int]:
    x0 = min(t["x0"] for t in line_tokens)
    y0 = min(t["y0"] for t in line_tokens)
    x1 = max(t["x1"] for t in line_tokens)
    y1 = max(t["y1"] for t in line_tokens)
    return x0, y0, x1, y1

# ---------------------------------------
# Step 3: Field extraction using line info
# ---------------------------------------

def _pick_company(lines: List[List[Dict[str, Any]]], img_h: int, cfg: Dict[str, Any]) -> Optional[str]:
    """
    Company: choose the best line in the top region.
    Scoring:
    - more letters, more uppercase, longer (but not too long)
    - contains business tokens: SDN/BHD/LTD/ENTERPRISE/TRADING/CO/INC
    - avoid tel/fax/email/invoice/receipt
    """
    if not lines:
        return None

    business_tokens = {"sdn", "bhd", "ltd", "enterprise", "trading", "company", "co", "inc", "shop"}
    bad_tokens = {"tel", "fax", "email", "receipt", "invoice", "date", "gst", "tax"}

    top_region = 0.22 * img_h  # top 22% of receipt

    best = None
    best_score = -1.0
    for line in lines[:15]:  # only early lines
        x0, y0, x1, y1 = _line_bbox(line)
        if y0 > top_region:
            break

        text = _line_text(line)
        if not text:
            continue

        tl = text.lower()
        if any(bt in tl for bt in bad_tokens):
            continue

        letters = sum(ch.isalpha() for ch in text)
        uppers = sum(ch.isupper() for ch in text)
        digits = sum(ch.isdigit() for ch in text)

        tokset = set(re.findall(r"[a-zA-Z]+", tl))
        bonus = 2.0 if tokset & business_tokens else 0.0

        # prefer mostly alphabetic, penalize too many digits
        score = (letters + 0.5 * uppers) - 1.5 * digits + bonus

        # avoid super short lines
        if len(text) < 6:
            score -= 5

        # avoid very long lines (often address)
        if len(text) > 55:
            score -= 2

        if score > best_score:
            best_score = score
            best = text

    if not best:
        return None

    return _clean_company_line(best)

def _pick_address(lines: List[List[Dict[str, Any]]], img_h: int) -> Optional[str]:
    """
    Address: find consecutive lines after the company that look like address.
    We stop when we hit metadata like Tel/Fax/Date/Cashier/Receipt.
    """
    if not lines:
        return None

    addr_markers = {"jalan", "road", "street", "st", "ave", "blvd", "lane", "ln", "rd", "taman", "no.", "no", "lot"}
    stop_markers = {"tel", "fax", "email", "receipt", "invoice", "date", "cashier", "time", "gst", "tax", "total", "qty"}

    # search in upper-middle region
    start_region = 0.12 * img_h
    end_region = 0.55 * img_h

    candidate_lines = []
    for line in lines:
        x0, y0, x1, y1 = _line_bbox(line)
        if y0 < start_region:
            continue
        if y0 > end_region:
            break
        txt = _line_text(line)
        if not txt:
            continue
        candidate_lines.append(txt)

    # find first line that contains address marker
    start_idx = None
    for i, txt in enumerate(candidate_lines):
        tl = txt.lower()
        # has some numbers and markers
        has_marker = any(m in tl for m in addr_markers)
        has_digit = any(ch.isdigit() for ch in txt)
        if has_marker and has_digit:
            start_idx = i
            break

    if start_idx is None:
        return None

    # take 1-4 lines starting from start_idx until stop marker
    parts = []
    for txt in candidate_lines[start_idx:start_idx + 5]:
        tl = txt.lower()
        if any(s in tl for s in stop_markers):
            break
        parts.append(txt)

    addr = _norm_ws(" ".join(parts))
    return addr if addr else None

def _pick_total(tokens: List[Dict[str, Any]], lines: List[List[Dict[str, Any]]], cfg: Dict[str, Any]) -> Optional[str]:
    """
    Total: layout-aware. Find TOTAL keyword tokens, then choose closest amount token.
    Preference:
    - same line to the right
    - otherwise nearest below
    """
    if not tokens:
        return None

    keywords = [k.lower() for k in cfg["baseline"].get("total_keywords", ["total"])]
    kw_tokens = [t for t in tokens if any(k in t["text"].lower() for k in keywords)]

    amt_tokens = [t for t in tokens if _is_amount(t["text"])]
    if not amt_tokens:
        return None

    # helper to score an amount relative to a keyword token
    def score_amount(kw: Dict[str, Any], amt: Dict[str, Any]) -> float:
        dx = amt["x0"] - kw["x1"]  # positive means to the right
        dy = amt["yc"] - kw["yc"]

        # same line-ish?
        same_line = abs(dy) <= max(10.0, 0.6 * kw["h"])
        to_right = dx >= -5  # allow slight overlap due to OCR boxes

        # prefer right on same line strongly
        if same_line and to_right:
            return abs(dx) + 0.5 * abs(dy)

        # else prefer below (dy positive) and not too far left
        below = dy >= 0
        penalty = 30.0 if not below else 0.0
        left_penalty = 20.0 if amt["xc"] < kw["xc"] else 0.0
        return abs(dx) + 1.2 * abs(dy) + penalty + left_penalty

    if kw_tokens:
        best_amt = None
        best_score = float("inf")
        for kw in kw_tokens:
            for amt in amt_tokens:
                s = score_amount(kw, amt)
                if s < best_score:
                    best_score = s
                    best_amt = amt
        return _normalize_amount(best_amt["text"]) if best_amt else None

    # fallback: last amount on page (common but weaker)
    # choose amount with largest y (lowest on receipt), then right-most
    amt_tokens_sorted = sorted(amt_tokens, key=lambda t: (t["y0"], t["x0"]))
    return _normalize_amount(amt_tokens_sorted[-1]["text"])

# -----------------------------
# Main improved baseline extractor
# -----------------------------

def extract_fields_baseline(ocr_doc: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """
    Improved baseline:
    - uses bboxes to reconstruct lines
    - company from top lines
    - address from consecutive lines in upper-middle
    - total via TOTAL keyword + nearest amount (layout-aware)
    - date via regex from reconstructed text
    """
    min_conf = float(cfg["baseline"].get("min_conf_for_use", 30))

    width = int(ocr_doc.get("width", 1) or 1)
    height = int(ocr_doc.get("height", 1) or 1)

    # 1) tokenize with bbox + confidence filtering
    tokens = _extract_tokens(ocr_doc, min_conf=min_conf)

    # 2) group tokens into lines
    lines = _group_tokens_into_lines(tokens)

    # 3) build full text from lines (more readable than raw join)
    text_by_lines = "\n".join(_line_text(line) for line in lines)
    full_text = ocr_doc.get("full_text") or text_by_lines

    # 4) extract fields
    date = _find_date(full_text)
    company = _pick_company(lines, img_h=height, cfg=cfg)
    address = _pick_address(lines, img_h=height)
    total = _pick_total(tokens, lines, cfg=cfg)

    return {"company": company, "date": date, "address": address, "total": total}
