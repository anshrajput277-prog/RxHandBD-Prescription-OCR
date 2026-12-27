"""Evaluation metrics, selective prediction, and error analysis for RxHandBD."""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


def levenshtein_distance(a: str, b: str) -> int:
    """Standard Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def levenshtein_ops(pred: str, ref: str) -> Tuple[int, int, int, List[Tuple[str, str]]]:
    """Return (substitutions, deletions, insertions, substitution_pairs) turning pred -> ref.

    Operations are measured in the direction stated in the paper:
    "character edits needed to turn greedy outputs into the labels".
    - substitution: pred[i] replaced by ref[j] -> pair recorded as (ref[j], pred[i]) or (pred[i], ref[j])
      We return (ref[j], pred[i]) so confusion reads gold -> predicted (e.g. N->n).
    - deletion: character in ref missing from pred (character the model missed)
    - insertion: extra character in pred not in ref
    Wait: paper says: "69% substitutions, 16% deletions (characters the model missed) and 15% insertions."
    So here deletions = chars in ref missed by pred; insertions = extra chars emitted by pred.
    """
    n, m = len(ref), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == pred[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,  # match/sub
                dp[i - 1][j] + 1,         # deletion (missed by model)
                dp[i][j - 1] + 1,         # insertion (extra char emitted)
            )

    subs = dels = ins = 0
    sub_pairs: List[Tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == pred[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 1:
                    subs += 1
                    sub_pairs.append((ref[i - 1], pred[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dels, ins, sub_pairs


def compute_cer_wer(
    preds: Sequence[str],
    refs: Sequence[str],
    case_insensitive: bool = False,
) -> Dict[str, float]:
    """Compute CER and single-word exact-match WER (both in %)."""
    assert len(preds) == len(refs), "preds and refs length mismatch"
    if len(refs) == 0:
        return {"cer": 0.0, "wer": 0.0, "n": 0, "total_edits": 0, "total_chars": 0}

    total_edits = 0
    total_chars = 0
    word_errors = 0
    for p, r in zip(preds, refs):
        ps = p.lower() if case_insensitive else p
        rs = r.lower() if case_insensitive else r
        total_edits += levenshtein_distance(ps, rs)
        total_chars += len(rs)
        if ps != rs:
            word_errors += 1

    cer = (total_edits / total_chars * 100.0) if total_chars > 0 else 0.0
    wer = (word_errors / len(refs) * 100.0)
    return {
        "cer": cer,
        "wer": wer,
        "n": len(refs),
        "total_edits": total_edits,
        "total_chars": total_chars,
    }


def compute_seen_unseen_metrics(
    preds: Sequence[str],
    refs: Sequence[str],
    train_vocab: set,
) -> Dict[str, Dict[str, float]]:
    """Compute overall, case-insensitive, seen, and unseen metrics."""
    overall = compute_cer_wer(preds, refs, case_insensitive=False)
    overall_ci = compute_cer_wer(preds, refs, case_insensitive=True)

    seen_p, seen_r, unseen_p, unseen_r = [], [], [], []
    for p, r in zip(preds, refs):
        if r in train_vocab:
            seen_p.append(p)
            seen_r.append(r)
        else:
            unseen_p.append(p)
            unseen_r.append(r)

    train_vocab_ci = {w.lower() for w in train_vocab}
    seen_rate = (len(seen_r) / len(refs) * 100.0) if refs else 0.0
    seen_rate_ci = (
        sum(1 for r in refs if r.lower() in train_vocab_ci) / len(refs) * 100.0
        if refs
        else 0.0
    )

    return {
        "all": overall,
        "all_ci": overall_ci,
        "seen": compute_cer_wer(seen_p, seen_r, case_insensitive=False),
        "unseen": compute_cer_wer(unseen_p, unseen_r, case_insensitive=False),
        "seen_rate": seen_rate,
        "seen_rate_ci": seen_rate_ci,
    }


def compute_error_detection_auroc(
    confidences: Sequence[float],
    preds: Sequence[str],
    refs: Sequence[str],
) -> float:
    """AUROC for detecting a wrong word (lower confidence -> higher error probability)."""
    y_true = np.array([1 if p != r else 0 for p, r in zip(preds, refs)], dtype=np.int32)
    scores = -np.array(confidences, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores) * 100.0)


def compute_risk_coverage_curve(
    confidences: Sequence[float],
    preds: Sequence[str],
    refs: Sequence[str],
    num_points: int = 100,
) -> Dict[str, List[float]]:
    """Compute error among accepted words as a function of coverage (%)."""
    conf = np.array(confidences, dtype=np.float64)
    errors = np.array([1.0 if p != r else 0.0 for p, r in zip(preds, refs)], dtype=np.float64)
    order = np.argsort(-conf, kind="stable")
    sorted_err = errors[order]
    n = len(sorted_err)
    cum_err = np.cumsum(sorted_err)

    coverages = []
    risks = []
    ks = np.unique(np.linspace(max(1, int(n * 0.05)), n, num_points, dtype=int))
    for k in ks:
        coverages.append(float(k / n * 100.0))
        risks.append(float(cum_err[k - 1] / k * 100.0))
    return {"coverage": coverages, "risk": risks}


def calibrate_and_transfer_thresholds(
    val_conf: Sequence[float],
    val_preds: Sequence[str],
    val_refs: Sequence[str],
    test_conf: Sequence[float],
    test_preds: Sequence[str],
    test_refs: Sequence[str],
    targets: Sequence[float] = (10.0, 20.0, 30.0),
) -> List[Dict[str, float]]:
    """Choose confidence thresholds on val targeting accepted-error rates, evaluate on test."""
    v_conf = np.array(val_conf, dtype=np.float64)
    v_err = np.array([1.0 if p != r else 0.0 for p, r in zip(val_preds, val_refs)], dtype=np.float64)
    t_conf = np.array(test_conf, dtype=np.float64)
    t_err = np.array([1.0 if p != r else 0.0 for p, r in zip(test_preds, test_refs)], dtype=np.float64)

    order = np.argsort(-v_conf, kind="stable")
    v_conf_s = v_conf[order]
    v_err_s = v_err[order]
    cum_err = np.cumsum(v_err_s)
    total_v = len(v_err_s)
    total_t_err = float(t_err.sum())

    rows = []
    for target in targets:
        best_k = 0
        for k in range(1, total_v + 1):
            err_rate = cum_err[k - 1] / k * 100.0
            if err_rate <= target:
                best_k = k
        if best_k == 0:
            threshold = float(v_conf_s[0] + 1e-6)
            val_cov = 0.0
            val_risk = 0.0
        else:
            threshold = float(v_conf_s[best_k - 1])
            val_cov = best_k / total_v * 100.0
            val_risk = float(cum_err[best_k - 1] / best_k * 100.0)

        accepted = t_conf >= threshold
        t_cov = float(accepted.mean() * 100.0)
        if accepted.sum() > 0:
            t_acc_err = float(t_err[accepted].mean() * 100.0)
        else:
            t_acc_err = float("nan")
        flagged = ~accepted
        t_errs_flagged = float(t_err[flagged].sum() / total_t_err * 100.0) if total_t_err > 0 else 100.0

        rows.append({
            "target_error": float(target),
            "threshold": threshold,
            "val_coverage": val_cov,
            "val_error_accepted": val_risk,
            "test_coverage": t_cov,
            "test_error_accepted": t_acc_err,
            "test_errors_flagged": t_errs_flagged,
        })
    return rows


def compute_edit_breakdown(preds: Sequence[str], refs: Sequence[str], top_k: int = 20) -> Dict:
    """Aggregate substitution, deletion, insertion counts and top confusion pairs."""
    total_subs = total_dels = total_ins = 0
    pair_counter: Counter = Counter()
    for p, r in zip(preds, refs):
        s, d, i, pairs = levenshtein_ops(p, r)
        total_subs += s
        total_dels += d
        total_ins += i
        pair_counter.update(pairs)

    total = total_subs + total_dels + total_ins
    case_only_errors = 0
    total_word_errors = 0
    for p, r in zip(preds, refs):
        if p != r:
            total_word_errors += 1
            if p.lower() == r.lower():
                case_only_errors += 1

    return {
        "total_edits": total,
        "substitutions": total_subs,
        "deletions": total_dels,
        "insertions": total_ins,
        "sub_pct": (total_subs / total * 100.0) if total else 0.0,
        "del_pct": (total_dels / total * 100.0) if total else 0.0,
        "ins_pct": (total_ins / total * 100.0) if total else 0.0,
        "case_only_word_errors": case_only_errors,
        "total_word_errors": total_word_errors,
        "case_only_pct": (case_only_errors / total_word_errors * 100.0) if total_word_errors else 0.0,
        "top_confusions": [
            {"gold": g, "pred": p, "count": c}
            for (g, p), c in pair_counter.most_common(top_k)
        ],
    }


def compute_frequency_buckets(
    greedy_preds: Sequence[str],
    hybrid_preds: Sequence[str],
    refs: Sequence[str],
    train_counts: Dict[str, int],
) -> List[Dict]:
    """Table VI: test WER by how often the label occurs in training."""
    buckets = [
        ("0 (unseen)", lambda c: c == 0),
        ("1–2", lambda c: 1 <= c <= 2),
        ("3–9", lambda c: 3 <= c <= 9),
        ("≥10", lambda c: c >= 10),
    ]
    rows = []
    for name, fn in buckets:
        gp, hp, rr = [], [], []
        for g, h, r in zip(greedy_preds, hybrid_preds, refs):
            if fn(train_counts.get(r, 0)):
                gp.append(g)
                hp.append(h)
                rr.append(r)
        gm = compute_cer_wer(gp, rr)
        hm = compute_cer_wer(hp, rr)
        rows.append({
            "bucket": name,
            "n": len(rr),
            "greedy_wer": gm["wer"],
            "hybrid_wer": hm["wer"],
            "greedy_cer": gm["cer"],
            "hybrid_cer": hm["cer"],
        })
    return rows


def compute_length_content_subsets(
    preds: Sequence[str],
    refs: Sequence[str],
) -> List[Dict]:
    """Table VII: greedy test error by label length and content."""
    subsets = [
        ("Length 2–4 chars", lambda r: 2 <= len(r) <= 4),
        ("Length 5–7 chars", lambda r: 5 <= len(r) <= 7),
        ("Length 8–10 chars", lambda r: 8 <= len(r) <= 10),
        ("Length 11+ chars", lambda r: len(r) >= 11),
        ("Labels containing digits", lambda r: any(ch.isdigit() for ch in r)),
        ("Multi-token labels", lambda r: " " in r.strip()),
    ]
    rows = []
    for name, fn in subsets:
        pp, rr = [], []
        for p, r in zip(preds, refs):
            if fn(r):
                pp.append(p)
                rr.append(r)
        m = compute_cer_wer(pp, rr)
        rows.append({"subset": name, "n": len(rr), "cer": m["cer"], "wer": m["wer"]})
    return rows
