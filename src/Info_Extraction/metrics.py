from __future__ import annotations
from typing import Dict, Optional
import re

def _norm(s: Optional[str]) -> str:
    if not s:
        return ""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.replace(",", "")
    return s

def exact_match(pred: Optional[str], gt: Optional[str]) -> int:
    return int(_norm(pred) == _norm(gt))

def field_metrics(preds: Dict[str, str], gts: Dict[str, str]) -> Dict[str, float]:
    fields = ["company", "date", "address", "total"]
    scores = {}
    for f in fields:
        scores[f] = exact_match(preds.get(f), gts.get(f))
    return scores
