# from __future__ import annotations
from pathlib import Path
from tqdm import tqdm
from PIL import Image

from src.utils.io import read_yaml, ensure_dir, write_json
from src.ingestion.preprocess import PreprocessConfig, preprocess_image
from src.ocr.run_tesseract import run_tesseract_wordlevel

def main():
    cfg = read_yaml("configs/phase1.yaml")

    raw_root = Path(cfg["dataset"]["raw_root"])
    image_glob = cfg["dataset"]["image_glob"]

    out_pre = Path(cfg["output"]["preprocessed_dir"])
    out_ocr = Path(cfg["output"]["ocr_json_dir"])
    out_meta = Path(cfg["output"]["meta_dir"])
    index_file = Path(cfg["output"]["index_file"])

    ensure_dir(out_pre)
    ensure_dir(out_ocr)
    ensure_dir(out_meta)

    p_cfg_raw = cfg["preprocess"]
    p_cfg = PreprocessConfig(
        enabled=bool(p_cfg_raw.get("enabled", True)),
        grayscale=bool(p_cfg_raw.get("grayscale", True)),
        resize_enabled=bool(p_cfg_raw.get("resize", {}).get("enabled", True)),
        max_width=int(p_cfg_raw.get("resize", {}).get("max_width", 1280)),
        denoise_enabled=bool(p_cfg_raw.get("denoise", {}).get("enabled", True)),
        denoise_h=int(p_cfg_raw.get("denoise", {}).get("h", 8)),
        threshold_enabled=bool(p_cfg_raw.get("threshold", {}).get("enabled", False)),
        threshold_method=str(p_cfg_raw.get("threshold", {}).get("method", "adaptive")),
    )

    o_cfg = cfg["ocr"]
    lang = str(o_cfg.get("lang", "eng"))
    psm = int(o_cfg.get("psm", 6))
    oem = int(o_cfg.get("oem", 3))
    min_conf = float(o_cfg.get("min_conf", 30))

    # Find images
    images = sorted(raw_root.glob(image_glob))
    images = [p for p in images if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]

    if not images:
        raise SystemExit(f"No images found under {raw_root} with glob {image_glob}")

    index = {
        "dataset": cfg["dataset"]["name"],
        "raw_root": str(raw_root),
        "count": 0,
        "docs": []
    }

    for img_path in tqdm(images, desc="Phase1 OCR"):
        doc_id = img_path.stem  # filename without extension
        rel_in_raw = img_path.relative_to(raw_root)

        # Load
        img = Image.open(img_path).convert("RGB")

        # Preprocess + save
        if p_cfg.enabled:
            img_pre = preprocess_image(img, p_cfg)
            # preserve train/test (and other) subfolders to avoid name clashes
            pre_rel = rel_in_raw.with_suffix(".png")
            pre_path = out_pre / pre_rel
            ensure_dir(pre_path.parent)
            img_pre.save(pre_path)
            ocr_img = img_pre
            used_image_path = str(pre_path)
        else:
            ocr_img = img
            used_image_path = str(img_path)

        # OCR
        doc = run_tesseract_wordlevel(
            img=ocr_img,
            doc_id=doc_id,
            image_path=used_image_path,
            lang=lang,
            psm=psm,
            oem=oem,
            min_conf=min_conf,
        )

        # Save JSON (mirror input folder structure for train/test separation)
        json_rel = rel_in_raw.with_suffix(".json")
        out_json = out_ocr / json_rel
        write_json(out_json, doc.to_dict())

        index["docs"].append({
            "doc_id": doc_id,
            "raw_image": str(rel_in_raw),
            "used_image": used_image_path,
            "ocr_json": str(out_json),
            "num_words": len(doc.words)
        })
        index["count"] += 1

    write_json(index_file, index)
    print(f"\nDone. Wrote {index['count']} OCR JSON files.")
    print(f"Index: {index_file}")

if __name__ == "__main__":
    main()
