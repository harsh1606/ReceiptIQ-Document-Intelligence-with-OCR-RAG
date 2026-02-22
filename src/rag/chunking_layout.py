from __future__ import annotations
from typing import Dict, Any, List, Tuple, Optional
import re

def _clean(s: str) -> str:
    s = (s or "").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _token_is_noise(t: str) -> bool:
    t = (t or "").strip()
    if not t:
        return True
    if re.fullmatch(r"[\W_]+", t):
        return True
    return False

def _extract_tokens(ocr: Dict[str, Any], min_conf: float = 0.0) -> List[Dict[str, Any]]:
    words = ocr.get("words", []) or []
    confs = ocr.get("conf", []) or []
    bboxes = ocr.get("bboxes_px", []) or []

    n = min(len(words), len(bboxes), len(confs) if confs else len(words))
    toks = []
    for i in range(n):
        w = str(words[i]).strip()
        if _token_is_noise(w):
            continue
        c = float(confs[i]) if confs else -1.0
        if c >= 0 and c < min_conf:
            continue
        x0, y0, x1, y1 = bboxes[i]
        if x1 <= x0 or y1 <= y0:
            continue
        toks.append({
            "text": w,
            "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
            "xc": (x0 + x1) / 2.0,
            "yc": (y0 + y1) / 2.0,
            "h": (y1 - y0),
        })
    return toks

def _group_lines(tokens: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    if not tokens:
        return []

    toks = sorted(tokens, key=lambda t: t["yc"])
    heights = sorted(t["h"] for t in toks)
    med_h = heights[len(heights)//2] if heights else 12
    y_thresh = max(8.0, 0.6 * float(med_h))

    lines: List[Dict[str, Any]] = []
    for t in toks:
        placed = False
        for line in lines:
            if abs(t["yc"] - line["yc"]) <= y_thresh:
                line["tokens"].append(t)
                line["yc"] = sum(x["yc"] for x in line["tokens"]) / len(line["tokens"])
                placed = True
                break
        if not placed:
            lines.append({"yc": t["yc"], "tokens": [t]})

    out = []
    for line in sorted(lines, key=lambda l: l["yc"]):
        out.append(sorted(line["tokens"], key=lambda t: t["x0"]))
    return out

def _line_text(line: List[Dict[str, Any]]) -> str:
    return _clean(" ".join(t["text"] for t in line))

def _line_bbox(line: List[Dict[str, Any]]) -> Tuple[int,int,int,int]:
    x0 = min(t["x0"] for t in line)
    y0 = min(t["y0"] for t in line)
    x1 = max(t["x1"] for t in line)
    y1 = max(t["y1"] for t in line)
    return x0,y0,x1,y1

def _classify_line(txt: str) -> str:
    """
    Very practical rule-based sectioning.
    """
    tl = txt.lower()

    # totals section keywords
    if any(k in tl for k in ["total", "subtotal", "sub total", "gst", "tax", "round", "rounded", "amount due", "balance", "payment", "cash", "change"]):
        return "totals"

    # item table-ish keywords
    if any(k in tl for k in ["qty", "quantity", "price", "amount", "desc", "description", "item", "code", "u.price"]):
        return "items"

    # header markers
    if any(k in tl for k in ["tel", "fax", "email", "invoice", "receipt", "reg", "company", "no.", "jalan", "road", "street", "taman"]):
        return "header"

    # default
    return "header"

def build_section_chunks_for_doc(
    ocr: Dict[str, Any],
    max_section_chars: int = 900,
    min_conf: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Output chunks with explicit 'section' = header/items/totals.
    """
    doc_id = ocr.get("doc_id", "unknown")
    tokens = _extract_tokens(ocr, min_conf=min_conf)
    lines = _group_lines(tokens)

    # build (y0,y1,text,section)
    line_rows = []
    for ln in lines:
        txt = _line_text(ln)
        if not txt:
            continue
        x0,y0,x1,y1 = _line_bbox(ln)
        section = _classify_line(txt)
        line_rows.append({"y0": y0, "y1": y1, "text": txt, "section": section})

    # merge consecutive lines of same section into chunks
    chunks = []
    cur_sec = None
    cur_lines: List[str] = []
    cur_start_y = None
    chunk_id = 0

    def flush():
        nonlocal chunk_id, cur_sec, cur_lines, cur_start_y
        if not cur_lines or not cur_sec:
            cur_sec, cur_lines, cur_start_y = None, [], None
            return
        text = _clean(" ".join(cur_lines))
        if text:
            chunks.append({
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "section": cur_sec,
                "text": text,
                "image_path": ocr.get("image_path"),
                "width": ocr.get("width"),
                "height": ocr.get("height"),
                "start_y": cur_start_y,
            })
            chunk_id += 1
        cur_sec, cur_lines, cur_start_y = None, [], None

    for row in line_rows:
        sec = row["section"]
        txt = row["text"]

        if cur_sec is None:
            cur_sec = sec
            cur_lines = [txt]
            cur_start_y = row["y0"]
            continue

        proposed = _clean(" ".join(cur_lines + [txt]))
        if sec != cur_sec or len(proposed) > max_section_chars:
            flush()
            cur_sec = sec
            cur_lines = [txt]
            cur_start_y = row["y0"]
        else:
            cur_lines.append(txt)

    flush()
    return chunks