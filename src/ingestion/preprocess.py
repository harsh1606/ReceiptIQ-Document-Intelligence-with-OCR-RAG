from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np
from PIL import Image

@dataclass
class PreprocessConfig:
    enabled: bool = True
    grayscale: bool = True
    resize_enabled: bool = True
    max_width: int = 1280
    denoise_enabled: bool = True
    denoise_h: int = 8
    threshold_enabled: bool = False
    threshold_method: str = "adaptive"  # adaptive | otsu

def pil_to_cv(img: Image.Image) -> np.ndarray:
    arr = np.array(img)
    if arr.ndim == 3:  # RGB
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr

def cv_to_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(arr)

def preprocess_image(img: Image.Image, cfg: PreprocessConfig) -> Image.Image:
    if not cfg.enabled:
        return img

    x = pil_to_cv(img)

    # grayscale
    if cfg.grayscale and x.ndim == 3:
        x = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)

    # resize (keep aspect)
    if cfg.resize_enabled:
        h, w = x.shape[:2]
        if w > cfg.max_width:
            scale = cfg.max_width / float(w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            x = cv2.resize(x, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # light denoise
    if cfg.denoise_enabled:
        if x.ndim == 2:
            x = cv2.fastNlMeansDenoising(x, None, h=cfg.denoise_h)
        else:
            x = cv2.fastNlMeansDenoisingColored(x, None, h=cfg.denoise_h, hColor=cfg.denoise_h)

    # optional thresholding
    if cfg.threshold_enabled:
        if x.ndim == 3:
            x = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        if cfg.threshold_method == "adaptive":
            x = cv2.adaptiveThreshold(
                x, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
            )
        elif cfg.threshold_method == "otsu":
            _, x = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return cv_to_pil(x)
