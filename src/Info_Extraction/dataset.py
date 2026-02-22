from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import json
import random
import re

def load_index(index_path: str) -> Dict[str, Any]:
    with open(index_path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_ocr_doc(ocr_json_path: str) -> Dict[str, Any]:
    with open(ocr_json_path, "r", encoding="utf-8") as f:
        return json.load(f)

def split_train_val(items: List[Dict[str, Any]], val_ratio: float, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    items = items[:]
    rng.shuffle(items)
    n_val = int(len(items) * val_ratio)
    return items[n_val:], items[:n_val]

def _parse_sroie_kv_text(text: str) -> Dict[str, str]:
    """
    Tries to parse SROIE-like ground truth text.
    Common formats:
      - {"company":"...", "date":"...", "address":"...", "total":"..."}
      - company: ...
        date: ...
      - key value in lines
    """
    text = text.strip()

    # JSON-style
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            return {k.lower(): str(v).strip() for k, v in obj.items()}
        except Exception:
            pass

    out: Dict[str, str] = {}
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        # key: value
        m = re.match(r"^\s*([A-Za-z_ ]+)\s*[:=]\s*(.+?)\s*$", ln)
        if m:
            k = m.group(1).strip().lower()
            v = m.group(2).strip()
            out[k] = v
    return out

def find_gt_for_doc(doc_id: str, raw_root: str, candidate_dirs: List[str]) -> Optional[Dict[str, str]]:
    """
    Attempts to locate a GT file for doc_id under multiple candidate directories.
    Tries doc_id.txt in each candidate directory.
    Returns dict with keys like company/date/address/total if found.
    """
    root = Path(raw_root)
    for rel_dir in candidate_dirs:
        p = root / rel_dir / f"{doc_id}.txt"
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            gt = _parse_sroie_kv_text(txt)
            # normalize expected keys
            norm = {}
            for k in ("company", "date", "address", "total"):
                if k in gt:
                    norm[k] = gt[k]
            return norm if norm else gt
    return None
