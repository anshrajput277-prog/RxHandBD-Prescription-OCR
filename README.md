---
title: RxHandBD Prescription OCR
emoji: 💊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# RxHandBD: Beyond the Random Split (Full Reproduction + Interactive Studio)

A complete, reproducible implementation and interactive web dashboard for the paper:

> **Beyond the Random Split: A Measured Baseline, Vocabulary-Aware Evaluation, Lexicon-Constrained Decoding and Review Flagging for Handwritten Prescription Word Recognition on RxHandBD**

## What Is Included

1. **Exact CRNN–BiLSTM–CTC Recogniser (`src/model.py`, ~2.23M parameters)**
   - Six `3×3` Conv–BatchNorm–ReLU blocks (`32, 64, 96, 96, 160, 160`) reducing `48×192` grayscale inputs to a `2×48` feature map
   - Concatenated into a 48-step sequence of 320-dim vectors
   - 2-layer BiLSTM (`192` units per direction, dropout `0.25`) + linear CTC head
2. **Exact Preprocessing & Mild Augmentation (`src/data_utils.py`)**
   - Grayscale → tight ink bounding box (`pixel < 160`, `+4px` margin) → resize `48×192` → invert → scale `[-1, 1]`
   - Deterministic `random` (seed 42, 85:15) and `id_block` (highest 669 IDs) validation splits
   - Full dataset audit (Table II): vocabulary overlap, case concentration by ID block, duplicate SHA-256 check
3. **Exact Vectorized CTC Forward Lexicon Decoding (`src/decoding.py`)**
   - **Greedy** (open vocabulary)
   - **Forced lexicon** (`Training` and optimistic `Formulary*`)
   - **Hybrid lexicon** with replacement margin `τ` tuned on validation from `{0,1,2,3,4,5,6,8,10,15,20,∞}`
   - Always preserves raw greedy transcription next to any lexicon replacement
4. **Selective Prediction & Error Analysis (`src/metrics.py`)**
   - Error-detection AUROC & risk–coverage curves
   - Threshold calibration on validation (`10%`, `20%`, `30%` target accepted error) and transfer test
   - Edit operation breakdown (substitutions, deletions, insertions) & top character confusions
   - Case-sensitive & case-insensitive metrics (`CER`, `CERci`, `WER`, `WERci`)
   - Breakdowns by training frequency (Table VI) and length/digits/multi-token (Table VII)
5. **Publication Figures (`src/plots.py`)**
   - Generates `fig1_samples.png` through `fig6_top_confusions.png` in `outputs/figures/`
6. **Interactive Streamlit App (`app.py`)**
   - Live prescription word OCR tester (pick from test set or upload your own image)
   - Preprocessing trace, raw-vs-lexicon side-by-side output, top-5 CTC candidates, and human review flag
   - Live **Paper vs Our Measured** comparison tables and interactive Plotly charts

## Team Setup (For Group Members)

All 5 trained checkpoints (`checkpoints/*.pt`), evaluation results (`outputs/*.json`), predictions (`outputs/predictions/`), and figures (`outputs/figures/`) are already included — **you do NOT need to retrain!**

```bash
# 1. Clone the repository
git clone https://github.com/anshrajput277-prog/RxHandBD-Prescription-OCR.git
cd RxHandBD-Prescription-OCR

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the RxHandBD dataset (Zenodo, 32 MB, MIT license)
python download_data.py

# 4. Run the interactive Streamlit dashboard
streamlit run app.py
```

## Cloud Deployment

- **Render** — Included [render.yaml](render.yaml) + CPU-only [requirements-deploy.txt](requirements-deploy.txt)
- **Hugging Face Spaces (Docker SDK, free 16 GB RAM)** — Included [Dockerfile](Dockerfile)
- **Streamlit Community Cloud** — Connect the GitHub repo and set main file to `app.py` (auto-downloads RxHandBD on first load)

## Quick Start (Python 3.13 + CUDA — Retraining)

```bash
# 1. Verify CRNN params (2.23M) and exact CTC forward math vs F.ctc_loss
py -3.13 -m src.verify

# 2. Train all 5 models (random seeds 0,1,2 + aug ablation + ID-block split)
py -3.13 -m src.train --epochs 40 --batch-size 32

# 3. Generate paper-style figures
py -3.13 -m src.plots

# 4. Launch the interactive Streamlit app
py -3.13 -m streamlit run app.py
```

## Dataset

This project uses the **real RxHandBD dataset** by Md. Masudul Islam (5,578 images: `4,463` train `P1116–P5578`, `1,115` test `P0001–P1115`, `1,456` train / `496` test / `1,787` union distinct labels, `561` seen / `554` unseen test images, `68` training chars + `'?'` test-only char, `713` multi-token labels).
- Automatically downloaded from Zenodo (`doi:10.5281/zenodo.18478741`, MIT license).
- Also auto-supports Mendeley Data Version 3 (`RxHandBD-ML.zip`, `doi:10.17632/dsb5r6vskg/3`, CC BY 4.0) if placed in `data/`.
- Preprocessing applies the paper's exact `<160` ink crop threshold on bright white-background images (`median >= 220`), and automatically adapts to `median - 40` on gray-paper crops so background pixels do not defeat bounding-box cropping.

## Safety & Clinical Disclaimer

All models and outputs in this repository are strictly for **research and educational benchmarking**. As demonstrated in the paper, handwritten prescription recognition errors remain substantial—especially on unseen drug names, digits (strengths), and multi-token labels. Always keep the original image and raw transcription, flag uncertain fields, and require confirmation by a qualified professional before any clinical or dispensing action.
