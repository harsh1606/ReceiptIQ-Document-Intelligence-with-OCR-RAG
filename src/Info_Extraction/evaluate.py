from __future__ import annotations
from typing import Dict, Any, List
from .metrics import field_metrics

def evaluate_predictions(items: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    items: list of {doc_id, pred{...}, gt{...}}
    Returns average exact match per field + overall average.
    """
    fields = ["company", "date", "address", "total"]
    totals = {f: 0 for f in fields}
    count = 0

    for it in items:
        gt = it.get("gt") or {}
        pred = it.get("pred") or {}
        if not gt:
            continue
        m = field_metrics(pred, gt)
        for f in fields:
            totals[f] += m[f]
        count += 1

    if count == 0:
        return {f: 0.0 for f in fields} | {"overall": 0.0, "count": 0}

    out = {f: totals[f] / count for f in fields}
    out["overall"] = sum(out[f] for f in fields) / len(fields)
    out["count"] = count
    return out
