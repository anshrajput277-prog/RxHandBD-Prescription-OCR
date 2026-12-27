"""Interactive Streamlit demo & evaluation dashboard for RxHandBD CRNN-CTC."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image, ImageDraw

from src.data_utils import discover_and_extract_dataset, preprocess_pil_image
from src.decoding import (
    CharVocab,
    ExactCTCLexiconScorer,
    apply_hybrid_rule,
    exact_ctc_log_prob_string,
    greedy_decode_single,
)
from src.model import CRNN, count_parameters


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CKPT_DIR = ROOT / "checkpoints"

# Reference numbers reported in the paper (Tables II–VII)
PAPER_REF = {
    "table3": {
        "Random val, 3 seeds": {"val_cer": "17.6 ± 0.1", "val_cer_ci": "14.5 ± 0.2", "val_wer": "57.0 ± 1.2", "test_cer": "32.7 ± 0.1", "test_cer_ci": "28.3 ± 0.1", "test_wer": "73.9 ± 0.6", "test_wer_ci": "62.6 ± 0.2"},
        "+ aug., random val": {"val_cer": "20.0", "val_cer_ci": "16.7", "val_wer": "60.1", "test_cer": "34.8", "test_cer_ci": "30.9", "test_wer": "76.3", "test_wer_ci": "66.3"},
        "ID-block val": {"val_cer": "31.3", "val_cer_ci": "17.6", "val_wer": "94.5", "test_cer": "33.1", "test_cer_ci": "30.6", "test_wer": "71.4", "test_wer_ci": "66.6"},
    },
    "table4": {
        "greedy": {"label": "Greedy (open)", "lex": "–", "all_cer": "32.7 ± 0.1", "all_wer": "73.9 ± 0.6", "seen_wer": "64.9 ± 1.8", "unseen_wer": "82.9 ± 1.1"},
        "forced_training": {"label": "Forced", "lex": "Training", "all_cer": "33.4 ± 0.1", "all_wer": "71.5 ± 0.1", "seen_wer": "43.4 ± 0.2", "unseen_wer": "100.0 ± 0.0"},
        "hybrid_training": {"label": "Hybrid (τ: rand. val)", "lex": "Training", "all_cer": "29.5 ± 0.0", "all_wer": "66.7 ± 0.2", "seen_wer": "44.3 ± 0.2", "unseen_wer": "89.4 ± 0.3"},
        "forced_formulary": {"label": "Forced*", "lex": "Formulary*", "all_cer": "23.8 ± 0.4", "all_wer": "51.2 ± 0.8", "seen_wer": "45.3 ± 0.4", "unseen_wer": "57.2 ± 1.6"},
        "hybrid_formulary": {"label": "Hybrid (same τ)*", "lex": "Formulary*", "all_cer": "25.6 ± 0.3", "all_wer": "52.4 ± 0.7", "seen_wer": "45.7 ± 0.4", "unseen_wer": "59.2 ± 1.6"},
    },
    "table5": [
        {"target": "10%", "val_cov": "8.7 ± 2.5", "test_cov": "7.0 ± 3.1", "test_err": "38.4 ± 5.4", "flagged": "96.2 ± 2.2"},
        {"target": "20%", "val_cov": "15.1 ± 1.2", "test_cov": "11.9 ± 1.5", "test_err": "42.7 ± 2.9", "flagged": "93.1 ± 1.3"},
        {"target": "30%", "val_cov": "28.8 ± 5.3", "test_cov": "22.7 ± 3.8", "test_err": "48.5 ± 3.5", "flagged": "84.9 ± 3.3"},
    ],
    "auroc_greedy": "74.0 ± 0.5",
    "auroc_hybrid": "70.2 ± 0.8",
}

st.set_page_config(
    page_title="RxHandBD · Prescription OCR & Audit Studio",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.badge-flag {display:inline-block;padding:4px 10px;border-radius:999px;background:#fde8e8;color:#9b1c1c;font-weight:600;font-size:0.85rem;border:1px solid #f8b4b4;}
.badge-ok {display:inline-block;padding:4px 10px;border-radius:999px;background:#def7ec;color:#03543f;font-weight:600;font-size:0.85rem;border:1px solid #84e1bc;}
.badge-warn {display:inline-block;padding:4px 10px;border-radius:999px;background:#fef3c7;color:#92400e;font-weight:600;font-size:0.85rem;border:1px solid #fcd34d;}
.badge-seen {display:inline-block;padding:2px 8px;border-radius:6px;background:#e1effe;color:#1e429f;font-size:0.8rem;font-weight:600;}
.badge-unseen {display:inline-block;padding:2px 8px;border-radius:6px;background:#fce8f3;color:#99154b;font-size:0.8rem;font-weight:600;}
</style>
""", unsafe_allow_html=True)


def fmt_ms(d: Optional[Dict]) -> str:
    if not d or "mean" not in d or math.isnan(d["mean"]):
        return "—"
    return f"{d['mean']:.1f} ± {d['std']:.1f}"


@st.cache_resource
def load_dataset_cached():
    if not (DATA_DIR / "rxhandbd" / "Train_Label.csv").exists() and not any(DATA_DIR.rglob("train_labels.csv")):
        import download_data
        with st.spinner("Downloading RxHandBD dataset (32 MB from Zenodo, first run only)..."):
            download_data.main()
    train_df, test_df, _ = discover_and_extract_dataset(DATA_DIR)
    tr_vocab = sorted(set(train_df["label"].tolist()))
    fm_vocab = sorted(set(train_df["label"].tolist()) | set(test_df["label"].tolist()))
    return train_df, test_df, tr_vocab, fm_vocab


@st.cache_resource
def load_model_cached(ckpt_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_DIR / ckpt_name, map_location=device, weights_only=False)
    vocab = CharVocab.from_dict(ckpt["vocab"])
    model = CRNN(num_classes=vocab.num_classes).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, vocab, device, ckpt


@st.cache_resource
def load_scorers_cached(ckpt_name: str):
    _, _, tr_vocab, fm_vocab = load_dataset_cached()
    _, vocab, device, _ = load_model_cached(ckpt_name)
    return (
        ExactCTCLexiconScorer(tr_vocab, vocab, device),
        ExactCTCLexiconScorer(fm_vocab, vocab, device),
    )


def load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    st.title("💊 RxHandBD · Beyond the Random Split")
    st.caption(
        "CRNN–BiLSTM–CTC Handwritten Prescription Word Recogniser · Vocabulary-Aware Evaluation · "
        "Exact CTC Lexicon Decoding · Selective Prediction & Review Flagging"
    )
    st.warning(
        "**Research Benchmark Only — Not for Clinical Use.** Every lexicon replacement always preserves the raw "
        "greedy transcription. Low-confidence outputs are flagged for qualified human verification.",
        icon="⚠️",
    )

    ckpts = sorted(p.name for p in CKPT_DIR.glob("*.pt"))
    if not ckpts:
        st.error("No trained checkpoints found in `checkpoints/`. Run `python -m src.train` first.")
        st.stop()

    summary = load_json(OUT_DIR / "summary.json")
    audit = load_json(OUT_DIR / "audit.json")

    # Sidebar controls
    with st.sidebar:
        st.header("Configuration")
        default_idx = ckpts.index("random_seed0.pt") if "random_seed0.pt" in ckpts else 0
        ckpt_name = st.selectbox("Model Checkpoint", ckpts, index=default_idx)
        model, vocab, device, ckpt_meta = load_model_cached(ckpt_name)
        st.caption(
            f"**Device:** `{device}`  \n"
            f"**Params:** `{count_parameters(model)/1e6:.2f}M`  \n"
            f"**Best Epoch:** `{ckpt_meta.get('epoch')}` (Val CER `{ckpt_meta.get('val_cer', 0):.1f}%`)"
        )
        st.divider()
        decoder_mode = st.selectbox(
            "Decoder Mode",
            [
                "Greedy (open vocabulary)",
                "Hybrid + Training Lexicon",
                "Forced + Training Lexicon",
                "Hybrid + Formulary* (optimistic)",
                "Forced + Formulary* (optimistic)",
            ],
            index=1,
        )
        tau = st.slider(
            "Replacement margin τ (nats)",
            min_value=0.0,
            max_value=20.0,
            value=15.0,
            step=1.0,
            help="Lexicon word replaces greedy output iff log P(w'|I) ≥ log P(ŷ|I) − τ.",
        )
        conf_threshold = st.slider(
            "Review-flag threshold (greedy geo-mean prob)",
            min_value=0.05,
            max_value=0.99,
            value=0.65,
            step=0.01,
            help="Words with confidence below this threshold are flagged for human review.",
        )

    tabs = st.tabs([
        "🔍 Live OCR & Review Demo",
        "📊 Paper vs Our Results",
        "🎯 Lexicon & Risk–Coverage",
        "🧪 Error & Dataset Audit",
    ])

    # ==================== TAB 1: LIVE OCR DEMO ====================
    with tabs[0]:
        col_left, col_right = st.columns([1.0, 1.3], gap="large")
        with col_left:
            st.subheader("Input Word Image")
            input_src = st.radio("Source", ["Pick from RxHandBD test set", "Upload custom image"], horizontal=True)

            pil_img = None
            gt_label = None
            img_id = None
            is_seen = None

            if input_src == "Pick from RxHandBD test set":
                train_df, test_df, tr_vocab, _ = load_dataset_cached()
                tr_vocab_set = set(tr_vocab)
                subset_filter = st.selectbox("Filter test pool", ["All test images", "Seen in train", "Unseen in train", "Contains digits", "Multi-token"])
                pool = test_df.copy()
                if subset_filter == "Seen in train":
                    pool = pool[pool["label"].isin(tr_vocab_set)]
                elif subset_filter == "Unseen in train":
                    pool = pool[~pool["label"].isin(tr_vocab_set)]
                elif subset_filter == "Contains digits":
                    pool = pool[pool["label"].apply(lambda s: any(c.isdigit() for c in s))]
                elif subset_filter == "Multi-token":
                    pool = pool[pool["label"].apply(lambda s: " " in s.strip())]

                if len(pool) == 0:
                    pool = test_df
                if st.button("🎲 Random Sample"):
                    st.session_state["sample_idx"] = int(np.random.randint(0, len(pool)))
                idx = st.session_state.get("sample_idx", 0) % len(pool)
                row = pool.iloc[idx]
                pil_img = Image.open(row["path"]).convert("RGB")
                gt_label = row["label"]
                img_id = row["id"]
                is_seen = gt_label in tr_vocab_set
                st.image(pil_img, caption=f"{img_id} · Ground Truth: '{gt_label}'", width=360)
            else:
                up = st.file_uploader("Upload a cropped prescription word image", type=["png", "jpg", "jpeg", "webp"])
                if up is not None:
                    pil_img = Image.open(up).convert("RGB")
                    st.image(pil_img, caption=up.name, width=360)

        with col_right:
            if pil_img is None:
                st.info("Upload an image or select a sample from the test set to run live recognition.")
            else:
                scaled, inter = preprocess_pil_image(pil_img, return_intermediates=True)
                tensor = torch.from_numpy(scaled).unsqueeze(0).unsqueeze(0).to(device)
                with torch.no_grad():
                    log_probs = model(tensor)[:, 0, :].cpu()  # (T, C)

                greedy_txt, geo_prob = greedy_decode_single(log_probs.numpy(), vocab)
                greedy_logp = exact_ctc_log_prob_string(log_probs, greedy_txt, vocab)

                tr_scorer, fm_scorer = load_scorers_cached(ckpt_name)
                use_formulary = "Formulary" in decoder_mode
                scorer = fm_scorer if use_formulary else tr_scorer
                lex_word, lex_logp = scorer.best_word(log_probs)
                top5 = scorer.top_k_words(log_probs, k=5)

                if decoder_mode.startswith("Greedy"):
                    final_txt, final_logp, replaced = greedy_txt, greedy_logp, False
                elif decoder_mode.startswith("Forced"):
                    final_txt, final_logp, replaced = lex_word, lex_logp, (lex_word != greedy_txt)
                else:
                    final_txt, final_logp, replaced = apply_hybrid_rule(greedy_txt, greedy_logp, lex_word, lex_logp, tau)

                needs_review = geo_prob < conf_threshold
                st.subheader("Recognition Output")

                m1, m2, m3 = st.columns(3)
                m1.metric("Final Output", final_txt if final_txt else "∅")
                m2.metric("Raw Greedy (preserved)", greedy_txt if greedy_txt else "∅")
                m3.metric("Greedy Confidence", f"{geo_prob*100:.1f}%")

                badges = []
                if needs_review:
                    badges.append('<span class="badge-flag">FLAGGED: Human Review Required</span>')
                else:
                    badges.append('<span class="badge-ok">Above Threshold</span>')
                if replaced:
                    badges.append('<span class="badge-warn">Lexicon Replaced Raw Output (lower field trust)</span>')
                if is_seen is True:
                    badges.append('<span class="badge-seen">Seen in Training</span>')
                elif is_seen is False:
                    badges.append('<span class="badge-unseen">UNSEEN in Training</span>')
                st.markdown(" ".join(badges), unsafe_allow_html=True)

                if gt_label is not None:
                    exact_match = (final_txt == gt_label)
                    ci_match = (final_txt.lower() == gt_label.lower())
                    st.write(
                        f"**Ground Truth:** `{gt_label}` · "
                        f"**Exact Match:** {'✅ Yes' if exact_match else '❌ No'} · "
                        f"**Case-Insensitive Match:** {'✅ Yes' if ci_match else '❌ No'}"
                    )

                st.write(
                    f"**Exact CTC log P(greedy):** `{greedy_logp:.2f}` · "
                    f"**Best Lexicon:** `{lex_word}` (`{lex_logp:.2f}`) · "
                    f"**Δ = lex − greedy:** `{lex_logp - greedy_logp:+.2f}` nats"
                )

                # Preprocessing pipeline visual
                with st.expander("Preprocessing Trace (Section IV-A: gray → ink bbox +4px → 48×192 → invert)", expanded=True):
                    box_img = inter["gray"].convert("RGB")
                    draw = ImageDraw.Draw(box_img)
                    draw.rectangle(inter["bbox"], outline=(220, 38, 38), width=3)
                    c1, c2, c3 = st.columns(3)
                    c1.image(box_img, caption="1. Grayscale + Crop Box", use_container_width=True)
                    c2.image(inter["cropped"], caption="2. Tight Ink Crop", use_container_width=True)
                    c3.image(inter["resized"], caption="3. Resized 48×192 Canvas", use_container_width=True)

                # Top-5 lexicon candidates
                st.markdown("**Top-5 Exact CTC Lexicon Candidates** " + (r"*(Formulary\*)*" if use_formulary else "*(Training Lexicon)*"))
                cand_df = pd.DataFrame([
                    {"Rank": i + 1, "Candidate": w, "Exact log P(w|I)": round(lp, 2), "Δ vs Greedy": round(lp - greedy_logp, 2)}
                    for i, (w, lp) in enumerate(top5)
                ])
                st.dataframe(cand_df, hide_index=True, use_container_width=True)

    # ==================== TAB 2: PAPER VS OURS ====================
    with tabs[1]:
        st.subheader("Table III · Validation vs Held-Out Test (Greedy Decoding, %)")
        if summary and "table3_random_val" in summary:
            t3 = summary["table3_random_val"]
            rows = [{
                "Condition": "Random val (3 seeds) — Ours",
                "Val CER": fmt_ms(t3["val_cer"]), "Val CERci": fmt_ms(t3["val_cer_ci"]), "Val WER": fmt_ms(t3["val_wer"]),
                "Test CER": fmt_ms(t3["test_cer"]), "Test CERci": fmt_ms(t3["test_cer_ci"]), "Test WER": fmt_ms(t3["test_wer"]), "Test WERci": fmt_ms(t3["test_wer_ci"]),
            }, {
                "Condition": "Random val (3 seeds) — Paper",
                "Val CER": PAPER_REF["table3"]["Random val, 3 seeds"]["val_cer"],
                "Val CERci": PAPER_REF["table3"]["Random val, 3 seeds"]["val_cer_ci"],
                "Val WER": PAPER_REF["table3"]["Random val, 3 seeds"]["val_wer"],
                "Test CER": PAPER_REF["table3"]["Random val, 3 seeds"]["test_cer"],
                "Test CERci": PAPER_REF["table3"]["Random val, 3 seeds"]["test_cer_ci"],
                "Test WER": PAPER_REF["table3"]["Random val, 3 seeds"]["test_wer"],
                "Test WERci": PAPER_REF["table3"]["Random val, 3 seeds"]["test_wer_ci"],
            }]
            if "table3_aug_seed0" in summary:
                a = summary["table3_aug_seed0"]
                rows.append({
                    "Condition": "+ aug. (seed 0) — Ours",
                    "Val CER": f"{a['val_cer']:.1f}", "Val CERci": f"{a['val_cer_ci']:.1f}", "Val WER": f"{a['val_wer']:.1f}",
                    "Test CER": f"{a['test_cer']:.1f}", "Test CERci": f"{a['test_cer_ci']:.1f}", "Test WER": f"{a['test_wer']:.1f}", "Test WERci": f"{a['test_wer_ci']:.1f}",
                })
                rows.append({
                    "Condition": "+ aug. (seed 0) — Paper",
                    "Val CER": PAPER_REF["table3"]["+ aug., random val"]["val_cer"],
                    "Val CERci": PAPER_REF["table3"]["+ aug., random val"]["val_cer_ci"],
                    "Val WER": PAPER_REF["table3"]["+ aug., random val"]["val_wer"],
                    "Test CER": PAPER_REF["table3"]["+ aug., random val"]["test_cer"],
                    "Test CERci": PAPER_REF["table3"]["+ aug., random val"]["test_cer_ci"],
                    "Test WER": PAPER_REF["table3"]["+ aug., random val"]["test_wer"],
                    "Test WERci": PAPER_REF["table3"]["+ aug., random val"]["test_wer_ci"],
                })
            if "table3_id_block_seed0" in summary:
                ib = summary["table3_id_block_seed0"]
                rows.append({
                    "Condition": "ID-block val (seed 0) — Ours",
                    "Val CER": f"{ib['val_cer']:.1f}", "Val CERci": f"{ib['val_cer_ci']:.1f}", "Val WER": f"{ib['val_wer']:.1f}",
                    "Test CER": f"{ib['test_cer']:.1f}", "Test CERci": f"{ib['test_cer_ci']:.1f}", "Test WER": f"{ib['test_wer']:.1f}", "Test WERci": f"{ib['test_wer_ci']:.1f}",
                })
                rows.append({
                    "Condition": "ID-block val (seed 0) — Paper",
                    "Val CER": PAPER_REF["table3"]["ID-block val"]["val_cer"],
                    "Val CERci": PAPER_REF["table3"]["ID-block val"]["val_cer_ci"],
                    "Val WER": PAPER_REF["table3"]["ID-block val"]["val_wer"],
                    "Test CER": PAPER_REF["table3"]["ID-block val"]["test_cer"],
                    "Test CERci": PAPER_REF["table3"]["ID-block val"]["test_cer_ci"],
                    "Test WER": PAPER_REF["table3"]["ID-block val"]["test_wer"],
                    "Test WERci": PAPER_REF["table3"]["ID-block val"]["test_wer_ci"],
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

            st.subheader("Table IV · Test Results by Decoder (Seen vs Unseen Vocabulary, %)")
            t4 = summary["table4_decoders"]
            d_rows = []
            for key in ["greedy", "forced_training", "hybrid_training", "forced_formulary", "hybrid_formulary"]:
                ref = PAPER_REF["table4"][key]
                ours = t4[key]
                d_rows.append({
                    "Decoder": ref["label"],
                    "Lexicon": ref["lex"],
                    "All CER (Ours / Paper)": f"{fmt_ms(ours['all_cer'])}  /  {ref['all_cer']}",
                    "All WER (Ours / Paper)": f"{fmt_ms(ours['all_wer'])}  /  {ref['all_wer']}",
                    "Seen WER (Ours / Paper)": f"{fmt_ms(ours['seen_wer'])}  /  {ref['seen_wer']}",
                    "Unseen WER (Ours / Paper)": f"{fmt_ms(ours['unseen_wer'])}  /  {ref['unseen_wer']}",
                })
            st.dataframe(pd.DataFrame(d_rows), hide_index=True, use_container_width=True)
            st.caption(f"Validation-selected replacement margin τ across seeds: `{summary.get('table4_tau_selected')}` · Balanced seen/unseen τ: `{summary.get('table4_tau_balanced')}`")

            # Interactive grouped bar chart for Fig 2
            fig_df = []
            for key in ["greedy", "forced_training", "hybrid_training", "forced_formulary", "hybrid_formulary"]:
                lbl = PAPER_REF["table4"][key]["label"]
                for grp, col_key in [("Seen", "seen_wer"), ("Unseen", "unseen_wer"), ("All test", "all_wer")]:
                    fig_df.append({"Decoder": lbl, "Subset": grp, "WER (%)": t4[key][col_key]["mean"], "SD": t4[key][col_key]["std"]})
            fig2 = px.bar(
                pd.DataFrame(fig_df), x="Decoder", y="WER (%)", color="Subset", error_y="SD",
                barmode="group", title="Measured Test WER by Decoder (Seen vs Unseen vs All)",
                color_discrete_map={"Seen": "#2B7BBA", "Unseen": "#E6862E", "All test": "#2A9D8F"},
            )
            fig2.update_layout(yaxis_range=[0, 110])
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Run training first to populate live results.")

    # ==================== TAB 3: LEXICON & RISK-COVERAGE ====================
    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Fig 3 · Replacement Margin τ Sensitivity")
            if summary and "tau_test_curve_mean" in summary:
                curve = summary["tau_test_curve_mean"]
                xs = [str(int(c["tau"])) if c["tau"] != "inf" else "∞" for c in curve]
                fig3 = go.Figure()
                fig3.add_trace(go.Scatter(x=xs, y=[c["seen_wer"]["mean"] for c in curve], mode="lines+markers", name="Seen words", line=dict(color="#2B7BBA")))
                fig3.add_trace(go.Scatter(x=xs, y=[c["unseen_wer"]["mean"] for c in curve], mode="lines+markers", name="Unseen words", line=dict(color="#E6862E")))
                fig3.add_trace(go.Scatter(x=xs, y=[c["all_wer"]["mean"] for c in curve], mode="lines+markers", name="All test words", line=dict(color="#2A9D8F")))
                fig3.update_layout(xaxis_title="Replacement margin τ (nats)", yaxis_title="Test WER (%)", yaxis_range=[35, 105])
                st.plotly_chart(fig3, use_container_width=True)
                st.caption("Diagnostic only — τ is NEVER selected on test data.")

        with c2:
            st.subheader("Fig 4 · Risk–Coverage Curve (Test Set)")
            run_data = load_json(OUT_DIR / "runs" / "random_seed0.json")
            if run_data:
                rcg = run_data["selective_prediction"]["rc_greedy"]
                rch = run_data["selective_prediction"]["rc_hybrid"]
                fig4 = go.Figure()
                fig4.add_trace(go.Scatter(x=rcg["coverage"], y=rcg["risk"], mode="lines", name="Greedy (geo-mean conf)", line=dict(color="#2B7BBA", width=2.5)))
                fig4.add_trace(go.Scatter(x=rch["coverage"], y=rch["risk"], mode="lines", name="Hybrid (CTC log-prob)", line=dict(color="#E6862E", width=2.5)))
                fig4.update_xaxes(autorange="reversed", title="Coverage: words accepted without review (%)")
                fig4.update_yaxes(title="Error among accepted (%)", range=[0, 85])
                st.plotly_chart(fig4, use_container_width=True)
                if summary:
                    st.caption(
                        f"**Error-detection AUROC** — Greedy: `{fmt_ms(summary.get('auroc_greedy'))}%` (Paper: `{PAPER_REF['auroc_greedy']}%`) · "
                        f"Hybrid: `{fmt_ms(summary.get('auroc_hybrid'))}%` (Paper: `{PAPER_REF['auroc_hybrid']}%`)"
                    )

        st.subheader("Table V · Transfer of Review Thresholds (Random Val → Held-Out Test, %)")
        if summary and "table5_threshold_transfer" in summary:
            t5_rows = []
            for ours, ref in zip(summary["table5_threshold_transfer"], PAPER_REF["table5"]):
                t5_rows.append({
                    "Target val error": ref["target"],
                    "Val coverage (Ours / Paper)": f"{fmt_ms(ours['val_coverage'])} / {ref['val_cov']}",
                    "Test coverage (Ours / Paper)": f"{fmt_ms(ours['test_coverage'])} / {ref['test_cov']}",
                    "Test error accepted (Ours / Paper)": f"{fmt_ms(ours['test_error_accepted'])} / {ref['test_err']}",
                    "Test errors flagged (Ours / Paper)": f"{fmt_ms(ours['test_errors_flagged'])} / {ref['flagged']}",
                })
            st.dataframe(pd.DataFrame(t5_rows), hide_index=True, use_container_width=True)

    # ==================== TAB 4: ERROR & DATASET AUDIT ====================
    with tabs[3]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Table VI · Test WER by Training Frequency")
            if summary and "table6_frequency_buckets" in summary:
                st.dataframe(pd.DataFrame([
                    {
                        "Train freq": r["bucket"], "n": r["n"],
                        "Greedy WER (%)": fmt_ms(r["greedy_wer"]),
                        "Hybrid WER (%)": fmt_ms(r["hybrid_wer"]),
                    }
                    for r in summary["table6_frequency_buckets"]
                ]), hide_index=True, use_container_width=True)

        with c2:
            st.subheader("Table VII · Greedy Error by Length & Content")
            if summary and "table7_length_content" in summary:
                st.dataframe(pd.DataFrame([
                    {
                        "Subset": r["subset"], "n": r["n"],
                        "CER (%)": fmt_ms(r["cer"]),
                        "WER (%)": fmt_ms(r["wer"]),
                    }
                    for r in summary["table7_length_content"]
                ]), hide_index=True, use_container_width=True)

        # Edit operation breakdown & confusions
        seed0 = load_json(OUT_DIR / "runs" / "random_seed0.json")
        if seed0:
            eb = seed0["error_analysis"]["edit_breakdown"]
            st.subheader(f"Character Edit Operations (Seed 0, Total Edits = {eb['total_edits']:,})")
            ec1, ec2, ec3, ec4 = st.columns(4)
            ec1.metric("Substitutions", f"{eb['sub_pct']:.1f}%", f"{eb['substitutions']:,} edits")
            ec2.metric("Deletions (missed)", f"{eb['del_pct']:.1f}%", f"{eb['deletions']:,} edits")
            ec3.metric("Insertions (extra)", f"{eb['ins_pct']:.1f}%", f"{eb['insertions']:,} edits")
            ec4.metric("Case-Only Word Errors", f"{eb['case_only_pct']:.1f}%", f"{eb['case_only_word_errors']} / {eb['total_word_errors']}")

            confs = eb["top_confusions"][:15]
            if confs:
                cdf = pd.DataFrame([{"Confusion": f"{c['gold']}→{c['pred']}", "Count": c["count"]} for c in confs])
                st.plotly_chart(px.bar(cdf, x="Confusion", y="Count", title="Top 15 Character Substitutions (Gold → Predicted)", color_discrete_sequence=["#C8553D"]), use_container_width=True)

        if audit:
            st.subheader("Dataset & Split Audit (Table II)")
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Images (train / test)", f"{audit['train_images']} / {audit['test_images']}")
            a2.metric("Distinct labels (tr/te/union)", f"{audit['distinct_train']} / {audit['distinct_test']} / {audit['distinct_union']}")
            a3.metric("Char inventory", f"{audit['char_inventory_size']} symbols")
            a4.metric("Byte-dup groups", f"{audit['duplicate_hash_groups']}")
            st.write(
                f"**Seen-rate (case-sensitive):** random val `{audit['seen_rate_random_val']}%` · "
                f"ID-block val `{audit['seen_rate_id_block_val']}%` · test `{audit['seen_rate_test']}%`  \n"
                f"**Seen-rate (ignoring case):** random val `{audit['seen_rate_ci_random_val']}%` · "
                f"ID-block val `{audit['seen_rate_ci_id_block_val']}%` · test `{audit['seen_rate_ci_test']}%`  \n"
                f"**All-lowercase labels:** `{audit['all_lowercase_count']}` (`{audit['all_lowercase_pct']}%`) · "
                f"**Multi-token:** `{audit['multi_token_count']}` (`{audit['multi_token_pct']}%`) · "
                f"**Length:** `{audit['label_len_min']}–{audit['label_len_max']}` (mean `{audit['label_len_mean']}`)"
            )
            if audit.get("lowercase_by_id_bin"):
                bdf = pd.DataFrame(audit["lowercase_by_id_bin"])
                st.plotly_chart(
                    px.bar(bdf, x="range", y="lowercase_pct", title="All-Lowercase Label Concentration by ID Block (%)"),
                    use_container_width=True,
                )

        # Prediction error explorer
        pred_csv = OUT_DIR / "predictions" / f"{Path(ckpt_name).stem}_test_preds.csv"
        if pred_csv.exists():
            st.subheader("Prediction & Replacement Explorer (Test Set)")
            pdf = pd.read_csv(pred_csv, keep_default_na=False)
            filt = st.selectbox("Show rows", ["All errors (greedy)", "Lexicon harmed unseen word", "Lexicon rescued seen word", "Case-only errors", "All test rows"])
            if filt == "All errors (greedy)":
                sub = pdf[pdf["greedy_pred"] != pdf["label"]]
            elif filt == "Lexicon harmed unseen word":
                sub = pdf[(~pdf["seen"]) & (pdf["greedy_pred"] == pdf["label"]) & (pdf["hybrid_train_pred"] != pdf["label"])]
                if len(sub) == 0:
                    sub = pdf[(~pdf["seen"]) & (pdf["hybrid_train_replaced"])]
            elif filt == "Lexicon rescued seen word":
                sub = pdf[(pdf["seen"]) & (pdf["greedy_pred"] != pdf["label"]) & (pdf["hybrid_train_pred"] == pdf["label"])]
            elif filt == "Case-only errors":
                sub = pdf[(pdf["greedy_pred"] != pdf["label"]) & (pdf["greedy_pred"].str.lower() == pdf["label"].str.lower())]
            else:
                sub = pdf
            st.caption(f"Showing {len(sub)} rows")
            st.dataframe(sub.head(200), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
