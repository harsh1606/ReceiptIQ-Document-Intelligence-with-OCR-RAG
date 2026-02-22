from pathlib import Path
from typing import Dict, Any, List

from src.utils.io import read_yaml, ensure_dir, write_json
from src.Info_Extraction.dataset import load_index, load_ocr_doc, split_train_val, find_gt_for_doc
from src.Info_Extraction.baseline_rules import extract_fields_baseline
from src.Info_Extraction.evaluate import evaluate_predictions


def _filter_docs_by_split(docs: List[Dict[str, Any]], split_name: str) -> List[Dict[str, Any]]:
    """
    Your combined index has raw_image like:
      train/img/XXXX.jpg
      test/img/YYYY.jpg

    So we filter by prefix. We also support "train_all" -> train.
    """
    if split_name in ("train", "train_all", "val"):
        prefix = "train/"
    elif split_name == "test":
        prefix = "test/"
    else:
        # no filtering
        return docs

    return [d for d in docs if str(d.get("raw_image", "")).startswith(prefix)]


def _run_split(cfg: Dict[str, Any], index_path: str, split_name: str, load_gt: bool) -> List[Dict[str, Any]]:
    idx = load_index(index_path)
    docs = idx["docs"]

    # ✅ Filter correctly even when split_name is train_all / val / test
    docs = _filter_docs_by_split(docs, split_name)

    out_items: List[Dict[str, Any]] = []
    for d in docs:
        ocr = load_ocr_doc(d["ocr_json"])
        doc_id = d["doc_id"]

        pred = extract_fields_baseline(ocr, cfg)

        item: Dict[str, Any] = {"doc_id": doc_id, "pred": pred}

        if load_gt:
            gt = find_gt_for_doc(doc_id, cfg["dataset"]["raw_root"], cfg["labels"]["candidates"])
            item["gt"] = gt

        out_items.append(item)

    out_dir = Path(cfg["output"]["out_dir"])
    ensure_dir(out_dir)

    out_path = out_dir / f"{split_name}_predictions.json"
    write_json(out_path, out_items)
    print(f"Wrote: {out_path} ({len(out_items)} docs)")

    return out_items


def main():
    cfg = read_yaml("configs/phase2_baseline.yaml")

    out_dir = Path(cfg["output"]["out_dir"])
    ensure_dir(out_dir)

    # ✅ Use ONE index file. If your YAML still has train_index/test_index,
    # set both to the same combined index path OR add dataset.index_file.
    index_path = cfg["dataset"].get("index_file") or cfg["dataset"].get("train_index") or cfg["dataset"].get("test_index")
    if not index_path:
        raise ValueError("Config missing dataset.index_file (or train_index/test_index).")

    # 1) Load TRAIN docs only (from combined index)
    train_items_all = _run_split(cfg, index_path, "train_all", load_gt=True)

    # 2) Split train into train/val
    val_ratio = float(cfg["split"].get("val_ratio", 0.2))
    seed = int(cfg["split"].get("seed", 42))
    train_items, val_items = split_train_val(train_items_all, val_ratio, seed)

    # Save train/val preds
    write_json(out_dir / "train_predictions.json", train_items)
    write_json(out_dir / "val_predictions.json", val_items)

    # 3) Evaluate on train + val
    metrics = {
        "train": evaluate_predictions(train_items),
        "val": evaluate_predictions(val_items),
    }

    # 4) Test predictions (TEST docs only, no GT)
    _run_split(cfg, index_path, "test", load_gt=False)

    # Save metrics
    write_json(out_dir / "metrics.json", metrics)
    print("\nMetrics written:", out_dir / "metrics.json")
    print("VAL overall:", metrics["val"].get("overall"))


if __name__ == "__main__":
    main()
