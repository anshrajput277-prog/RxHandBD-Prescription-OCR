"""Training and full evaluation pipeline reproducing the RxHandBD paper."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data_utils import (
    RxHandBDDataset,
    audit_dataset,
    ctc_collate_fn,
    discover_and_extract_dataset,
    make_validation_splits,
    save_split_manifests,
)
from .decoding import (
    BLANK_IDX,
    CharVocab,
    ExactCTCLexiconScorer,
    apply_hybrid_rule,
    exact_ctc_log_prob_string,
    greedy_decode_single,
    tune_tau_on_validation,
)
from .metrics import (
    calibrate_and_transfer_thresholds,
    compute_cer_wer,
    compute_edit_breakdown,
    compute_error_detection_auroc,
    compute_frequency_buckets,
    compute_length_content_subsets,
    compute_risk_coverage_curve,
    compute_seen_unseen_metrics,
)
from .model import CRNN, count_parameters


TAU_GRID = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, float("inf")]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_log_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[torch.Tensor, List[str], List[str]]:
    """Run model inference and return log_probs (N, T, C), labels, ids."""
    model.eval()
    all_lp = []
    all_labels = []
    all_ids = []
    for imgs, _, _, labels, ids in loader:
        imgs = imgs.to(device, non_blocking=True)
        lp = model(imgs)  # (T, B, C)
        all_lp.append(lp.permute(1, 0, 2).cpu())  # (B, T, C)
        all_labels.extend(labels)
        all_ids.extend(ids)
    return torch.cat(all_lp, dim=0), all_labels, all_ids


def decode_greedy_batch(log_probs_ntc: torch.Tensor, vocab: CharVocab) -> Tuple[List[str], List[float], List[float]]:
    """Greedy decode batch returning (texts, geo_mean_probs, exact_ctc_log_probs)."""
    texts = []
    geo_probs = []
    exact_logps = []
    np_lp = log_probs_ntc.numpy()
    for i in range(np_lp.shape[0]):
        txt, gp = greedy_decode_single(np_lp[i], vocab)
        texts.append(txt)
        geo_probs.append(gp)
        exact_logps.append(exact_ctc_log_prob_string(log_probs_ntc[i], txt, vocab))
    return texts, geo_probs, exact_logps


def score_lexicon_batch(
    log_probs_ntc: torch.Tensor,
    scorer: ExactCTCLexiconScorer,
) -> Tuple[List[str], List[float]]:
    """Return best lexicon word and exact CTC log-prob for each sample."""
    words = []
    scores = []
    for i in range(log_probs_ntc.shape[0]):
        w, s = scorer.best_word(log_probs_ntc[i])
        words.append(w)
        scores.append(s)
    return words, scores


def train_single_run(
    run_name: str,
    split_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_train_vocab: List[str],
    formulary_vocab: List[str],
    train_counts: Dict[str, int],
    device: torch.device,
    seed: int = 0,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    augment: bool = False,
    ckpt_dir: Path = Path("checkpoints"),
    out_dir: Path = Path("outputs"),
    resume: bool = False,
) -> Dict:
    """Train one CRNN-CTC run matching Section V and evaluate all decoders + selective prediction."""
    set_seed(seed)
    t_start = time.time()

    run_json_path = out_dir / "runs" / f"{run_name}.json"
    if resume and run_json_path.exists():
        print(f"[SKIP] {run_name} already completed ({run_json_path})")
        with open(run_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Build character vocabulary from the *training* split labels (matching Section IV-B:
    # "over the 68 training characters plus the CTC blank. Characters that do not occur
    # in the training labels cannot be produced and are counted as errors.")
    # Note: to match the exact 68 training chars of the released training partition
    # while keeping validation OOV honest, we build vocab from the full released train_df chars
    # or split train_df chars; check both counts in log.
    train_chars = sorted(set("".join(train_df["label"].tolist())))
    vocab = CharVocab(train_chars)

    print(f"\n{'='*72}")
    print(f"[RUN] {run_name} | split={split_name} | seed={seed} | augment={augment}")
    print(f"      train={len(train_df)} | val={len(val_df)} | test={len(test_df)} | chars={len(vocab.chars)} (+blank={vocab.num_classes})")
    print(f"{'='*72}")

    train_ds = RxHandBDDataset(train_df, vocab, augment=augment, cache_images=True, seed=seed)
    val_ds = RxHandBDDataset(val_df, vocab, augment=False, cache_images=True)
    test_ds = RxHandBDDataset(test_df, vocab, augment=False, cache_images=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=ctc_collate_fn, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=ctc_collate_fn, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=ctc_collate_fn, num_workers=0, pin_memory=(device.type == "cuda"))

    model = CRNN(num_classes=vocab.num_classes).to(device)
    params = count_parameters(model)
    print(f"[MODEL] CRNN-CTC trainable params: {params:,} ({params/1e6:.2f}M) | device={device}")

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
    )

    best_val_cer = float("inf")
    best_epoch = 0
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    history = []

    if resume and ckpt_path.exists():
        print(f"[RESUME] Found existing checkpoint {ckpt_path}, skipping training loop and running full evaluation.")
        _ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        best_epoch = int(_ck.get("epoch", 0))
        best_val_cer = float(_ck.get("val_cer", float("inf")))
        train_secs = 0.0
    else:
        for epoch in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            n_batches = 0
            for imgs, targets, target_lens, _, _ in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                target_lens = target_lens.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                log_probs = model(imgs)  # (T, B, C)
                T, B, _ = log_probs.shape
                input_lens = torch.full((B,), T, dtype=torch.long, device=device)

                loss = criterion(log_probs, targets, input_lens, target_lens)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                scheduler.step()

                ep_loss += float(loss.item())
                n_batches += 1

            avg_loss = ep_loss / max(1, n_batches)

            # Evaluate on validation set (greedy)
            val_lp, val_refs, _ = predict_log_probs(model, val_loader, device)
            val_np = val_lp.numpy()
            val_preds = [greedy_decode_single(val_np[i], vocab)[0] for i in range(val_np.shape[0])]
            vm = compute_cer_wer(val_preds, val_refs, case_insensitive=False)
            vm_ci = compute_cer_wer(val_preds, val_refs, case_insensitive=True)

            history.append({
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_cer": round(vm["cer"], 2),
                "val_cer_ci": round(vm_ci["cer"], 2),
                "val_wer": round(vm["wer"], 2),
                "val_wer_ci": round(vm_ci["wer"], 2),
            })

            improved = ""
            if vm["cer"] < best_val_cer:
                best_val_cer = vm["cer"]
                best_epoch = epoch
                torch.save({
                    "run_name": run_name,
                    "split_name": split_name,
                    "seed": seed,
                    "augment": augment,
                    "epoch": epoch,
                    "val_cer": vm["cer"],
                    "vocab": vocab.to_dict(),
                    "model_state": model.state_dict(),
                }, ckpt_path)
                improved = " *BEST*"

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs or improved:
                print(
                    f"  Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
                    f"val CER={vm['cer']:.2f}% (ci {vm_ci['cer']:.2f}%) | "
                    f"val WER={vm['wer']:.2f}%{improved}"
                )

        train_secs = time.time() - t_start
        print(f"[DONE TRAINING] {run_name} in {train_secs:.1f}s | best epoch={best_epoch} | best val CER={best_val_cer:.2f}%")

    # Reload best checkpoint for full evaluation
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    print("[EVAL] Running exact CTC decoding (Greedy, Forced/Hybrid Training, Forced/Hybrid Formulary*)...")
    val_lp, val_refs, val_ids = predict_log_probs(model, val_loader, device)
    test_lp, test_refs, test_ids = predict_log_probs(model, test_loader, device)

    val_greedy, val_geo_prob, val_greedy_logp = decode_greedy_batch(val_lp, vocab)
    test_greedy, test_geo_prob, test_greedy_logp = decode_greedy_batch(test_lp, vocab)

    released_train_vocab_set = set(full_train_vocab)
    derived_train_vocab_set = set(train_df["label"].tolist())

    # Exact CTC forward scoring over Training lexicon & Formulary lexicon
    tr_scorer = ExactCTCLexiconScorer(full_train_vocab, vocab, device)
    fm_scorer = ExactCTCLexiconScorer(formulary_vocab, vocab, device)

    t_dec = time.time()
    val_tr_words, val_tr_scores = score_lexicon_batch(val_lp, tr_scorer)
    test_tr_words, test_tr_scores = score_lexicon_batch(test_lp, tr_scorer)
    test_fm_words, test_fm_scores = score_lexicon_batch(test_lp, fm_scorer)
    print(f"[EVAL] Exact CTC lexicon scoring finished in {time.time() - t_dec:.1f}s")

    # Tune tau on validation set using Training lexicon (overall WER & balanced seen/unseen WER)
    val_seen_mask = [r in derived_train_vocab_set for r in val_refs]
    tau_selected, tau_val_curve = tune_tau_on_validation(
        val_greedy, val_greedy_logp, val_tr_words, val_tr_scores, val_refs,
        tau_grid=TAU_GRID, seen_mask=val_seen_mask, mode="overall_wer",
    )
    tau_balanced, _ = tune_tau_on_validation(
        val_greedy, val_greedy_logp, val_tr_words, val_tr_scores, val_refs,
        tau_grid=TAU_GRID, seen_mask=val_seen_mask, mode="balanced_wer",
    )

    # Apply decoders on test set
    def eval_hybrid(greedy, g_lp, lex_w, lex_lp, tau):
        preds, chosen_lp, replaced = [], [], []
        for g, gl, lw, ll in zip(greedy, g_lp, lex_w, lex_lp):
            p, cl, rep = apply_hybrid_rule(g, gl, lw, ll, tau)
            preds.append(p)
            chosen_lp.append(cl)
            replaced.append(rep)
        return preds, chosen_lp, replaced

    test_hyb_tr_preds, test_hyb_tr_logp, test_hyb_tr_rep = eval_hybrid(
        test_greedy, test_greedy_logp, test_tr_words, test_tr_scores, tau_selected
    )
    test_hyb_tr_bal_preds, _, _ = eval_hybrid(
        test_greedy, test_greedy_logp, test_tr_words, test_tr_scores, tau_balanced
    )
    test_hyb_fm_preds, test_hyb_fm_logp, test_hyb_fm_rep = eval_hybrid(
        test_greedy, test_greedy_logp, test_fm_words, test_fm_scores, tau_selected
    )

    # Compute validation greedy metrics (Table III)
    val_greedy_m = compute_cer_wer(val_greedy, val_refs, case_insensitive=False)
    val_greedy_ci = compute_cer_wer(val_greedy, val_refs, case_insensitive=True)

    # Test decoder metrics (Table IV)
    decoders_test = {
        "greedy": compute_seen_unseen_metrics(test_greedy, test_refs, released_train_vocab_set),
        "forced_training": compute_seen_unseen_metrics(test_tr_words, test_refs, released_train_vocab_set),
        "hybrid_training": compute_seen_unseen_metrics(test_hyb_tr_preds, test_refs, released_train_vocab_set),
        "hybrid_training_balanced": compute_seen_unseen_metrics(test_hyb_tr_bal_preds, test_refs, released_train_vocab_set),
        "forced_formulary": compute_seen_unseen_metrics(test_fm_words, test_refs, released_train_vocab_set),
        "hybrid_formulary": compute_seen_unseen_metrics(test_hyb_fm_preds, test_refs, released_train_vocab_set),
    }

    # Tau sensitivity curve on test (Fig 3 — diagnostic only, NOT used for selection)
    tau_test_curve = []
    for tau in TAU_GRID:
        tp, _, _ = eval_hybrid(test_greedy, test_greedy_logp, test_tr_words, test_tr_scores, tau)
        tm = compute_seen_unseen_metrics(tp, test_refs, released_train_vocab_set)
        tau_test_curve.append({
            "tau": "inf" if math.isinf(tau) else float(tau),
            "all_wer": tm["all"]["wer"],
            "seen_wer": tm["seen"]["wer"],
            "unseen_wer": tm["unseen"]["wer"],
            "all_cer": tm["all"]["cer"],
        })

    # Selective prediction / Review flagging (Table V, Fig 4)
    auroc_greedy = compute_error_detection_auroc(test_geo_prob, test_greedy, test_refs)
    auroc_hybrid = compute_error_detection_auroc(test_hyb_tr_logp, test_hyb_tr_preds, test_refs)
    rc_greedy = compute_risk_coverage_curve(test_geo_prob, test_greedy, test_refs)
    rc_hybrid = compute_risk_coverage_curve(test_hyb_tr_logp, test_hyb_tr_preds, test_refs)
    threshold_transfer = calibrate_and_transfer_thresholds(
        val_geo_prob, val_greedy, val_refs,
        test_geo_prob, test_greedy, test_refs,
        targets=(10.0, 20.0, 30.0),
    )

    # Error analysis (Table VI, Table VII, edit breakdown)
    edit_breakdown = compute_edit_breakdown(test_greedy, test_refs, top_k=25)
    freq_buckets = compute_frequency_buckets(test_greedy, test_hyb_tr_preds, test_refs, train_counts)
    len_content = compute_length_content_subsets(test_greedy, test_refs)

    # Save per-sample predictions CSV
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_rows = []
    for i in range(len(test_refs)):
        r = test_refs[i]
        pred_rows.append({
            "id": test_ids[i],
            "label": r,
            "seen": r in released_train_vocab_set,
            "train_freq": train_counts.get(r, 0),
            "greedy_pred": test_greedy[i],
            "greedy_conf": round(test_geo_prob[i], 5),
            "greedy_logp": round(test_greedy_logp[i], 4),
            "forced_train_pred": test_tr_words[i],
            "forced_train_logp": round(test_tr_scores[i], 4),
            "hybrid_train_pred": test_hyb_tr_preds[i],
            "hybrid_train_logp": round(test_hyb_tr_logp[i], 4),
            "hybrid_train_replaced": test_hyb_tr_rep[i],
            "forced_formulary_pred": test_fm_words[i],
            "forced_formulary_logp": round(test_fm_scores[i], 4),
            "hybrid_formulary_pred": test_hyb_fm_preds[i],
        })
    pd.DataFrame(pred_rows).to_csv(pred_dir / f"{run_name}_test_preds.csv", index=False)

    # Save run summary JSON
    result = {
        "run_name": run_name,
        "split_name": split_name,
        "seed": seed,
        "augment": augment,
        "params": params,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_seconds": round(train_secs, 1),
        "vocab_size_chars": len(vocab.chars),
        "tau_selected": "inf" if math.isinf(tau_selected) else float(tau_selected),
        "tau_balanced": "inf" if math.isinf(tau_balanced) else float(tau_balanced),
        "val_greedy": {
            "cer": val_greedy_m["cer"],
            "wer": val_greedy_m["wer"],
            "cer_ci": val_greedy_ci["cer"],
            "wer_ci": val_greedy_ci["wer"],
        },
        "test_decoders": decoders_test,
        "tau_val_curve": [
            {k: ("inf" if isinstance(v, float) and math.isinf(v) else v) for k, v in row.items()}
            for row in tau_val_curve
        ],
        "tau_test_curve": tau_test_curve,
        "selective_prediction": {
            "auroc_greedy": auroc_greedy,
            "auroc_hybrid": auroc_hybrid,
            "rc_greedy": rc_greedy,
            "rc_hybrid": rc_hybrid,
            "threshold_transfer": threshold_transfer,
        },
        "error_analysis": {
            "edit_breakdown": edit_breakdown,
            "frequency_buckets": freq_buckets,
            "length_content": len_content,
        },
        "history": history,
    }

    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    with open(runs_dir / f"{run_name}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    g_all = decoders_test["greedy"]["all"]
    g_ci = decoders_test["greedy"]["all_ci"]
    g_seen = decoders_test["greedy"]["seen"]
    g_unseen = decoders_test["greedy"]["unseen"]
    h_all = decoders_test["hybrid_training"]["all"]
    h_unseen = decoders_test["hybrid_training"]["unseen"]
    print(
        f"[RESULT] {run_name} | Val CER={val_greedy_m['cer']:.1f}% | "
        f"Test Greedy CER={g_all['cer']:.1f}% (ci {g_ci['cer']:.1f}%), WER={g_all['wer']:.1f}% "
        f"(Seen {g_seen['wer']:.1f}%, Unseen {g_unseen['wer']:.1f}%) | "
        f"Hybrid(tau={result['tau_selected']}) WER={h_all['wer']:.1f}% (Unseen {h_unseen['wer']:.1f}%) | "
        f"AUROC={auroc_greedy:.1f}%"
    )
    return result


def aggregate_experiment(out_dir: Path) -> Dict:
    """Aggregate all completed runs into paper-style Tables III–VII JSON."""
    runs_dir = out_dir / "runs"
    runs = {}
    for p in sorted(runs_dir.glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        runs[data["run_name"]] = data

    main_runs = [v for k, v in runs.items() if k.startswith("random_seed")]
    aug_run = runs.get("random_aug_seed0")
    id_run = runs.get("id_block_seed0")

    def mean_std(vals):
        arr = np.array([v for v in vals if not (isinstance(v, float) and math.isnan(v))], dtype=np.float64)
        if len(arr) == 0:
            return {"mean": float("nan"), "std": float("nan"), "n": 0}
        return {
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std(ddof=1) if len(arr) > 1 else 0.0), 2),
            "n": int(len(arr)),
        }

    summary = {"runs_completed": sorted(runs.keys())}

    if main_runs:
        summary["table3_random_val"] = {
            "val_cer": mean_std([r["val_greedy"]["cer"] for r in main_runs]),
            "val_cer_ci": mean_std([r["val_greedy"]["cer_ci"] for r in main_runs]),
            "val_wer": mean_std([r["val_greedy"]["wer"] for r in main_runs]),
            "val_wer_ci": mean_std([r["val_greedy"]["wer_ci"] for r in main_runs]),
            "test_cer": mean_std([r["test_decoders"]["greedy"]["all"]["cer"] for r in main_runs]),
            "test_cer_ci": mean_std([r["test_decoders"]["greedy"]["all_ci"]["cer"] for r in main_runs]),
            "test_wer": mean_std([r["test_decoders"]["greedy"]["all"]["wer"] for r in main_runs]),
            "test_wer_ci": mean_std([r["test_decoders"]["greedy"]["all_ci"]["wer"] for r in main_runs]),
        }
        summary["table4_decoders"] = {}
        for dec in ["greedy", "forced_training", "hybrid_training", "forced_formulary", "hybrid_formulary"]:
            summary["table4_decoders"][dec] = {
                "all_cer": mean_std([r["test_decoders"][dec]["all"]["cer"] for r in main_runs]),
                "all_wer": mean_std([r["test_decoders"][dec]["all"]["wer"] for r in main_runs]),
                "seen_wer": mean_std([r["test_decoders"][dec]["seen"]["wer"] for r in main_runs]),
                "unseen_wer": mean_std([r["test_decoders"][dec]["unseen"]["wer"] for r in main_runs]),
                "seen_cer": mean_std([r["test_decoders"][dec]["seen"]["cer"] for r in main_runs]),
                "unseen_cer": mean_std([r["test_decoders"][dec]["unseen"]["cer"] for r in main_runs]),
            }
        summary["table4_tau_selected"] = [r["tau_selected"] for r in main_runs]
        summary["table4_tau_balanced"] = [r["tau_balanced"] for r in main_runs]

        # Table V threshold transfer
        t5 = []
        for idx, target in enumerate([10.0, 20.0, 30.0]):
            t5.append({
                "target_error": target,
                "val_coverage": mean_std([r["selective_prediction"]["threshold_transfer"][idx]["val_coverage"] for r in main_runs]),
                "test_coverage": mean_std([r["selective_prediction"]["threshold_transfer"][idx]["test_coverage"] for r in main_runs]),
                "test_error_accepted": mean_std([r["selective_prediction"]["threshold_transfer"][idx]["test_error_accepted"] for r in main_runs]),
                "test_errors_flagged": mean_std([r["selective_prediction"]["threshold_transfer"][idx]["test_errors_flagged"] for r in main_runs]),
            })
        summary["table5_threshold_transfer"] = t5
        summary["auroc_greedy"] = mean_std([r["selective_prediction"]["auroc_greedy"] for r in main_runs])
        summary["auroc_hybrid"] = mean_std([r["selective_prediction"]["auroc_hybrid"] for r in main_runs])

        # Table VI frequency buckets
        t6 = []
        for idx in range(len(main_runs[0]["error_analysis"]["frequency_buckets"])):
            ref = main_runs[0]["error_analysis"]["frequency_buckets"][idx]
            t6.append({
                "bucket": ref["bucket"],
                "n": ref["n"],
                "greedy_wer": mean_std([r["error_analysis"]["frequency_buckets"][idx]["greedy_wer"] for r in main_runs]),
                "hybrid_wer": mean_std([r["error_analysis"]["frequency_buckets"][idx]["hybrid_wer"] for r in main_runs]),
            })
        summary["table6_frequency_buckets"] = t6

        # Table VII length & content
        t7 = []
        for idx in range(len(main_runs[0]["error_analysis"]["length_content"])):
            ref = main_runs[0]["error_analysis"]["length_content"][idx]
            t7.append({
                "subset": ref["subset"],
                "n": ref["n"],
                "cer": mean_std([r["error_analysis"]["length_content"][idx]["cer"] for r in main_runs]),
                "wer": mean_std([r["error_analysis"]["length_content"][idx]["wer"] for r in main_runs]),
            })
        summary["table7_length_content"] = t7

        # Mean tau sensitivity curve
        n_taus = len(main_runs[0]["tau_test_curve"])
        summary["tau_test_curve_mean"] = []
        for idx in range(n_taus):
            tau_val = main_runs[0]["tau_test_curve"][idx]["tau"]
            summary["tau_test_curve_mean"].append({
                "tau": tau_val,
                "all_wer": mean_std([r["tau_test_curve"][idx]["all_wer"] for r in main_runs]),
                "seen_wer": mean_std([r["tau_test_curve"][idx]["seen_wer"] for r in main_runs]),
                "unseen_wer": mean_std([r["tau_test_curve"][idx]["unseen_wer"] for r in main_runs]),
            })

    if aug_run:
        summary["table3_aug_seed0"] = {
            "val_cer": aug_run["val_greedy"]["cer"],
            "val_cer_ci": aug_run["val_greedy"]["cer_ci"],
            "val_wer": aug_run["val_greedy"]["wer"],
            "val_wer_ci": aug_run["val_greedy"]["wer_ci"],
            "test_cer": aug_run["test_decoders"]["greedy"]["all"]["cer"],
            "test_cer_ci": aug_run["test_decoders"]["greedy"]["all_ci"]["cer"],
            "test_wer": aug_run["test_decoders"]["greedy"]["all"]["wer"],
            "test_wer_ci": aug_run["test_decoders"]["greedy"]["all_ci"]["wer"],
        }
    if id_run:
        summary["table3_id_block_seed0"] = {
            "val_cer": id_run["val_greedy"]["cer"],
            "val_cer_ci": id_run["val_greedy"]["cer_ci"],
            "val_wer": id_run["val_greedy"]["wer"],
            "val_wer_ci": id_run["val_greedy"]["wer_ci"],
            "test_cer": id_run["test_decoders"]["greedy"]["all"]["cer"],
            "test_cer_ci": id_run["test_decoders"]["greedy"]["all_ci"]["cer"],
            "test_wer": id_run["test_decoders"]["greedy"]["all"]["wer"],
            "test_wer_ci": id_run["test_decoders"]["greedy"]["all_ci"]["wer"],
            "tau_selected": id_run["tau_selected"],
            "unseen_greedy_wer": id_run["test_decoders"]["greedy"]["unseen"]["wer"],
            "unseen_hybrid_wer": id_run["test_decoders"]["hybrid_training"]["unseen"]["wer"],
        }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate RxHandBD CRNN-CTC suite")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--skip-aug", action="store_true")
    parser.add_argument("--skip-id-block", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[ENV] Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_df, test_df, root = discover_and_extract_dataset(data_dir)
    print(f"[DATA] Loaded train={len(train_df)}, test={len(test_df)} from {root}")

    audit = audit_dataset(train_df, test_df, check_duplicates=True)
    with open(out_dir / "audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    save_split_manifests(train_df, test_df, out_dir / "splits")

    print(
        f"[AUDIT] Total={audit['total_images']} | Distinct train/test/union={audit['distinct_train']}/{audit['distinct_test']}/{audit['distinct_union']} | "
        f"Chars={audit['char_inventory_size']} | Seen-rate rand/id/test={audit['seen_rate_random_val']}%/{audit['seen_rate_id_block_val']}%/{audit['seen_rate_test']}%"
    )

    val_count = min(669, max(1, int(round(len(train_df) * 0.15))))
    splits = make_validation_splits(train_df, val_count=val_count, seed=42)
    rand_tr, rand_val = splits["random"]
    id_tr, id_val = splits["id_block"]

    full_train_vocab = sorted(set(train_df["label"].tolist()))
    formulary_vocab = sorted(set(train_df["label"].tolist()) | set(test_df["label"].tolist()))
    train_counts = dict(Counter(train_df["label"].tolist()))

    # 1. Main random-val runs (seeds 0, 1, 2)
    for s in args.seeds:
        train_single_run(
            run_name=f"random_seed{s}",
            split_name="random",
            train_df=rand_tr,
            val_df=rand_val,
            test_df=test_df,
            full_train_vocab=full_train_vocab,
            formulary_vocab=formulary_vocab,
            train_counts=train_counts,
            device=device,
            seed=s,
            epochs=args.epochs,
            batch_size=args.batch_size,
            augment=False,
            ckpt_dir=ckpt_dir,
            out_dir=out_dir,
            resume=args.resume,
        )

    # 2. Mild augmentation ablation (seed 0)
    if not args.skip_aug:
        train_single_run(
            run_name="random_aug_seed0",
            split_name="random",
            train_df=rand_tr,
            val_df=rand_val,
            test_df=test_df,
            full_train_vocab=full_train_vocab,
            formulary_vocab=formulary_vocab,
            train_counts=train_counts,
            device=device,
            seed=0,
            epochs=args.epochs,
            batch_size=args.batch_size,
            augment=True,
            ckpt_dir=ckpt_dir,
            out_dir=out_dir,
            resume=args.resume,
        )

    # 3. ID-block validation split (seed 0)
    if not args.skip_id_block:
        train_single_run(
            run_name="id_block_seed0",
            split_name="id_block",
            train_df=id_tr,
            val_df=id_val,
            test_df=test_df,
            full_train_vocab=full_train_vocab,
            formulary_vocab=formulary_vocab,
            train_counts=train_counts,
            device=device,
            seed=0,
            epochs=args.epochs,
            batch_size=args.batch_size,
            augment=False,
            ckpt_dir=ckpt_dir,
            out_dir=out_dir,
            resume=args.resume,
        )

    summary = aggregate_experiment(out_dir)
    print(f"\n[COMPLETE] Summary saved to {out_dir / 'summary.json'} | Runs: {summary['runs_completed']}")


if __name__ == "__main__":
    main()
