# Doc Intel: OCR → Information Extraction → RAG Q&A (with Citations)

A practical **Document Intelligence** pipeline built on the **SROIE (ICDAR 2019)** receipt dataset.

**Phases**
- **Phase 1 — OCR**: Tesseract word-level OCR → words, confidences, bounding boxes → JSON per receipt  
- **Phase 2 — IE Baseline**: layout-aware rule baseline for `{company, date, address, total}` + evaluation on train/val  
- **Phase 3 — RAG**: hybrid retrieval (**BM25 + FAISS embeddings**) to answer questions over receipts with **evidence citations**

---

## What you can do

- Run OCR on receipt images → produce structured OCR JSON
- Extract key fields (baseline) and compute validation metrics
- Ask questions like:
  - “What is the total on receipt `X51005268262`?”
  - “Find receipts that mention `GST 6%`”
  - “Which receipts mention a return policy?”
- Get answers backed by citations: `[doc_id#chunk_id]`

---

## Repo structure

```
configs/
  phase1.yaml
  phase2_baseline.yaml
  phase3_rag.yaml
src/
  ingestion/              # preprocessing for OCR (grayscale/resize/denoise/etc.)
  ocr/                    # tesseract OCR -> OCR JSON schema
  Info_Extraction/        # Phase 2 baseline extractor + eval
  rag/                    # Phase 3 chunking + indexing + retrieval + answering
run_phase1.py
run_phase2_baseline.py
run_phase3_build_index.py
run_phase3_query.py
data/
  raw/                    # (NOT committed) SROIE dataset
  interim/                # preprocessed images
  processed/
    ocr/                  # phase 1 OCR JSON
    ie_baseline/          # phase 2 predictions + metrics
    rag/                  # phase 3 chunks + indexes
reports/
  phase2_metrics.json     # (optional) saved metrics
  phase3_examples.md      # (optional) example queries + outputs
```

---

## Dataset

This project is intended to run on **SROIE (ICDAR 2019)** receipts.

**Expected raw layout** (under `data/raw/SROIE2019/`):
```
train/img/*.jpg
train/entities/*.txt   (or similar GT folders depending on your dataset variant)
test/img/*.jpg
```

> Don’t commit the dataset to GitHub. Add `data/` to `.gitignore`.

---

## Installation

Create and activate a virtualenv (recommended):

```bash
python -m venv doc_intel_env
source doc_intel_env/bin/activate
pip install -r requirements.txt
pip install -r requirements_phase3.txt
```

### Install Tesseract (macOS)
You installed `pytesseract` already, but you also need the **Tesseract binary**:

```bash
brew install tesseract
tesseract --version
```

If `tesseract --version` works, Phase 1 OCR will work.

---

## Phase 1 — OCR

### Config
Edit `configs/phase1.yaml`:
- `dataset.raw_root`: points to your SROIE folder
- `dataset.image_glob`: usually `**/*.jpg`
- output paths for preprocessed images + OCR JSON

### Run
```bash
python run_phase1.py
```

**Outputs**
- Preprocessed images (optional): `data/interim/images_preprocessed/sroie/...`
- OCR JSON per receipt: `data/processed/ocr/sroie/.../*.json`
- OCR index: `data/processed/meta/sroie_ocr_index.json`

---

## Phase 2 — Information Extraction baseline

### Config
Edit `configs/phase2_baseline.yaml`:
- `dataset.index_file`: your Phase 1 OCR index JSON
- `labels.candidates`: candidate GT folders (varies by SROIE packaging)
- `baseline.total_keywords`: keyword list for totals

### Run
```bash
python run_phase2_baseline.py
```

**Outputs**
- `data/processed/ie_baseline/train_predictions.json`
- `data/processed/ie_baseline/val_predictions.json`
- `data/processed/ie_baseline/test_predictions.json`
- `data/processed/ie_baseline/metrics.json`

Example (your project may vary):
- validation overall exact-match baseline around ~0.30+ (date strongest; address hardest)

---

## Phase 3 — RAG (Hybrid Retrieval)

Phase 3 builds:
- **BM25** index for keyword search
- **FAISS** index for semantic search (SentenceTransformers embeddings)
- chunk store in `chunks.jsonl`

### Config
Edit `configs/phase3_rag.yaml`:
- `dataset.ocr_root`: should point to `data/processed/ocr/sroie`
- `embeddings.model_name`: default `sentence-transformers/all-MiniLM-L6-v2`

> If you upgraded to *layout-aware chunking*, your config chunking section may look like:
```yaml
chunking:
  max_section_chars: 900
  min_conf: 0.0
```

### Build index
```bash
python run_phase3_build_index.py
```

**Outputs**
- `data/processed/rag/sroie/chunks.jsonl`
- `data/processed/rag/sroie/bm25.pkl`
- `data/processed/rag/sroie/faiss.index`
- `data/processed/rag/sroie/embeddings.npy`
- `data/processed/rag/sroie/meta.json`

### Query
```bash
python run_phase3_query.py
```

Try:
- `What is the total on receipt X51005268262?`
- `Find receipts that mention GST 6%`
- `Which receipts mention return policy?`

**Citations**
Answers cite evidence as:
- `[doc_id#chunk_id]`

---

## Testing checklist (quick)

After building Phase 3 index:

1) Confirm a doc exists in chunks:
```bash
grep -n '"doc_id": "X51005268262"' data/processed/rag/sroie/chunks.jsonl | head
```

2) Confirm totals sections exist (if layout chunking enabled):
```bash
grep -c '"section": "totals"' data/processed/rag/sroie/chunks.jsonl
```

3) Run query and ensure citation doc_id matches the requested receipt.

---

## Troubleshooting

### “Warning: unauthenticated requests to the HF Hub”
This is a HuggingFace rate-limit warning while downloading the embedding model. It’s safe to ignore.  
If you want, set `HF_TOKEN` in your shell to speed downloads.

### “zsh: command not found: tesseract”
Install Tesseract binary:
```bash
brew install tesseract
```

### Phase 3 doc-id query returns no evidence
- Make sure the receipt exists in `chunks.jsonl`
- Rebuild index: `python run_phase3_build_index.py`

---

## Roadmap (if you want to go deeper)

- Train **LayoutLMv3** token classifier on SROIE for robust IE (replace heuristics)
- Build a Streamlit UI: upload receipt → ask question → show citations + highlighted regions
- Add evaluation:
  - retrieval recall@k
  - answer accuracy for totals/dates (with numeric tolerance)

---

## Credits
- Dataset: **ICDAR 2019 SROIE** Robust Reading Challenge (Scanned Receipts OCR and Information Extraction).
