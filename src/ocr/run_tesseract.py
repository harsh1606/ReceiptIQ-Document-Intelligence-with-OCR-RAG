from __future__ import annotations
from typing import Tuple, List
from PIL import Image
import pytesseract
from pytesseract import Output

from .ocr_schema import OCRDoc

def _normalize_bbox_1000(bbox_px: List[int], width: int, height: int) -> List[int]:
    x0, y0, x1, y1 = bbox_px
    # clamp + scale to 0..1000
    x0 = max(0, min(x0, width))
    x1 = max(0, min(x1, width))
    y0 = max(0, min(y0, height))
    y1 = max(0, min(y1, height))

    nx0 = int(1000 * x0 / max(1, width))
    nx1 = int(1000 * x1 / max(1, width))
    ny0 = int(1000 * y0 / max(1, height))
    ny1 = int(1000 * y1 / max(1, height))

    # ensure valid ordering
    nx0, nx1 = sorted([nx0, nx1])
    ny0, ny1 = sorted([ny0, ny1])
    return [nx0, ny0, nx1, ny1]

def run_tesseract_wordlevel(
    img: Image.Image,
    doc_id: str,
    image_path: str,
    lang: str = "eng",
    psm: int = 6,
    oem: int = 3,
    min_conf: float = 30.0,
) -> OCRDoc:
    width, height = img.size

    config = f"--oem {oem} --psm {psm}"
    data = pytesseract.image_to_data(img, lang=lang, config=config, output_type=Output.DICT)

    words: List[str] = []
    confs: List[float] = []
    bboxes_px: List[List[int]] = []
    bboxes_1000: List[List[int]] = []

    n = len(data["text"])
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue

        conf = float(data["conf"][i]) if data["conf"][i] != "-1" else -1.0
        if conf >= 0 and conf < min_conf:
            continue

        x, y, w, h = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
        bbox = [x, y, x + w, y + h]

        words.append(txt)
        confs.append(conf)
        bboxes_px.append(bbox)
        bboxes_1000.append(_normalize_bbox_1000(bbox, width, height))

    # Simple full_text: join with spaces (you can improve later by line grouping)
    full_text = " ".join(words)

    return OCRDoc(
        doc_id=doc_id,
        image_path=image_path,
        width=width,
        height=height,
        words=words,
        conf=confs,
        bboxes_px=bboxes_px,
        bboxes_1000=bboxes_1000,
        full_text=full_text,
    )
