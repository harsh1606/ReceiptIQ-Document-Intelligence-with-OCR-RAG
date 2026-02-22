from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

@dataclass
class OCRDoc:
    doc_id: str
    image_path: str
    width: int
    height: int
    words: List[str]
    conf: List[float]
    bboxes_px: List[List[int]]      # [x0,y0,x1,y1] pixels
    bboxes_1000: List[List[int]]    # [x0,y0,x1,y1] normalized 0..1000
    full_text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
