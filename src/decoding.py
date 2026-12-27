"""CTC decoders: Greedy, Exact Forward Lexicon Scoring, Forced & Hybrid Lexicon.

All lexicon entries are scored EXACTLY as log P(w | I) under the CTC model using a
vectorized PyTorch forward algorithm (zero beam approximation).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


BLANK_IDX = 0
NEG_INF = -1e30


class CharVocab:
    """Character vocabulary with blank fixed at index 0."""

    def __init__(self, chars: Sequence[str]):
        unique_chars = sorted(set(chars))
        self.chars: List[str] = unique_chars
        self.char_to_idx: Dict[str, int] = {c: i + 1 for i, c in enumerate(unique_chars)}
        self.idx_to_char: Dict[int, str] = {i + 1: c for i, c in enumerate(unique_chars)}
        self.idx_to_char[BLANK_IDX] = ""

    @property
    def num_classes(self) -> int:
        return len(self.chars) + 1  # +1 for CTC blank

    def encode(self, text: str) -> Optional[List[int]]:
        """Encode string to indices; returns None if any char is out-of-vocabulary."""
        out = []
        for ch in text:
            idx = self.char_to_idx.get(ch)
            if idx is None:
                return None
            out.append(idx)
        return out

    def decode_indices(self, indices: Sequence[int]) -> str:
        return "".join(self.idx_to_char[i] for i in indices if i != BLANK_IDX)

    def to_dict(self) -> Dict:
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, data: Dict) -> "CharVocab":
        return cls(data["chars"])


def greedy_decode_single(log_probs_tc: np.ndarray, vocab: CharVocab) -> Tuple[str, float]:
    """Greedy best-path CTC decode with collapse.

    Returns:
        (text, geo_mean_char_prob)
    Paper Section IV-D: "For greedy output we use the geometric-mean probability
    of the emitted characters as a confidence score."
    """
    best_ids = np.argmax(log_probs_tc, axis=-1)
    best_logp = log_probs_tc[np.arange(len(best_ids)), best_ids]

    chars = []
    emitted_logp = []
    prev = -1
    for idx, lp in zip(best_ids, best_logp):
        if idx != prev and idx != BLANK_IDX:
            chars.append(vocab.idx_to_char[int(idx)])
            emitted_logp.append(float(lp))
        prev = int(idx)

    text = "".join(chars)
    if not emitted_logp:
        return text, 0.0
    geo_mean_prob = float(math.exp(sum(emitted_logp) / len(emitted_logp)))
    return text, geo_mean_prob


class ExactCTCLexiconScorer:
    """Vectorized exact CTC forward algorithm over an arbitrary word lexicon."""

    def __init__(self, lexicon: Sequence[str], vocab: CharVocab, device: torch.device):
        self.vocab = vocab
        self.device = device
        self.words: List[str] = list(dict.fromkeys(lexicon))  # preserve order, dedup

        encodable_words: List[str] = []
        encodable_seqs: List[List[int]] = []
        for w in self.words:
            enc = vocab.encode(w)
            if enc is not None and len(enc) > 0:
                encodable_words.append(w)
                encodable_seqs.append(enc)

        self.enc_words = encodable_words
        self.num_encodable = len(encodable_words)

        if self.num_encodable == 0:
            self.z = None
            return

        lengths = [len(s) for s in encodable_seqs]
        max_s = max(2 * l + 1 for l in lengths)
        self.max_s = max_s

        z = torch.zeros((self.num_encodable, max_s), dtype=torch.long)
        skip_mask = torch.zeros((self.num_encodable, max_s), dtype=torch.bool)
        end_idx_1 = torch.zeros(self.num_encodable, dtype=torch.long)
        end_idx_2 = torch.zeros(self.num_encodable, dtype=torch.long)
        valid_len_mask = torch.zeros((self.num_encodable, max_s), dtype=torch.bool)

        for i, seq in enumerate(encodable_seqs):
            l = len(seq)
            ext_len = 2 * l + 1
            for k, c in enumerate(seq):
                z[i, 2 * k + 1] = c
            valid_len_mask[i, :ext_len] = True
            for s in range(2, ext_len):
                if z[i, s] != BLANK_IDX and z[i, s] != z[i, s - 2]:
                    skip_mask[i, s] = True
            end_idx_1[i] = 2 * l - 1
            end_idx_2[i] = 2 * l

        self.z = z.to(device)
        self.skip_mask = skip_mask.to(device)
        self.valid_len_mask = valid_len_mask.to(device)
        self.end_idx_1 = end_idx_1.to(device)
        self.end_idx_2 = end_idx_2.to(device)
        self.row_idx = torch.arange(self.num_encodable, device=device)

    @torch.no_grad()
    def score_all(self, log_probs_tc: torch.Tensor) -> torch.Tensor:
        """Compute exact log P(w | I) for all encodable lexicon words.

        Args:
            log_probs_tc: (T, C) tensor of log-probabilities.
        Returns:
            (num_encodable,) float32 tensor of exact CTC log-probabilities.
        """
        if self.num_encodable == 0:
            return torch.empty(0, device=self.device)

        lp = log_probs_tc.to(self.device, dtype=torch.float32)  # (T, C)
        T = lp.shape[0]
        M, S = self.num_encodable, self.max_s

        # Gather emission scores for every (t, word, state): (T, M, S)
        # Note: T=48, M~1787, S~37 => 3.1M floats (~12.6 MB). Super fast on GPU or CPU!
        emit_all = lp[:, self.z]  # (T, M, S)

        alpha = torch.full((M, S), NEG_INF, device=self.device, dtype=torch.float32)
        alpha[:, 0] = emit_all[0, :, 0]
        if S > 1:
            alpha[:, 1] = emit_all[0, :, 1]

        for t in range(1, T):
            stay = alpha
            step1 = torch.full_like(alpha, NEG_INF)
            step1[:, 1:] = alpha[:, :-1]
            step2 = torch.full_like(alpha, NEG_INF)
            step2[:, 2:] = torch.where(self.skip_mask[:, 2:], alpha[:, :-2], torch.full_like(alpha[:, :-2], NEG_INF))

            prev = torch.logaddexp(torch.logaddexp(stay, step1), step2)
            alpha = torch.where(self.valid_len_mask, prev + emit_all[t], torch.full_like(alpha, NEG_INF))

        last1 = alpha[self.row_idx, self.end_idx_1]
        last2 = alpha[self.row_idx, self.end_idx_2]
        return torch.logaddexp(last1, last2)

    @torch.no_grad()
    def best_word(self, log_probs_tc: torch.Tensor) -> Tuple[str, float]:
        if self.num_encodable == 0:
            return "", NEG_INF
        scores = self.score_all(log_probs_tc)
        best_idx = int(torch.argmax(scores).item())
        return self.enc_words[best_idx], float(scores[best_idx].item())

    @torch.no_grad()
    def top_k_words(self, log_probs_tc: torch.Tensor, k: int = 5) -> List[Tuple[str, float]]:
        if self.num_encodable == 0:
            return []
        scores = self.score_all(log_probs_tc)
        kk = min(k, self.num_encodable)
        vals, idxs = torch.topk(scores, kk)
        return [(self.enc_words[int(i.item())], float(v.item())) for v, i in zip(vals, idxs)]


@torch.no_grad()
def exact_ctc_log_prob_string(log_probs_tc: torch.Tensor, text: str, vocab: CharVocab) -> float:
    """Compute exact log P(text | I) for a single string using the CTC forward algorithm."""
    enc = vocab.encode(text)
    if enc is None:
        return NEG_INF
    T = log_probs_tc.shape[0]
    if len(enc) == 0:
        # Only blank path
        return float(log_probs_tc[:, BLANK_IDX].sum().item())

    L = len(enc)
    S = 2 * L + 1
    if T < L:
        return NEG_INF

    lp = log_probs_tc.to(dtype=torch.float64)
    z = [BLANK_IDX] * S
    for i, c in enumerate(enc):
        z[2 * i + 1] = c

    alpha = torch.full((S,), NEG_INF, dtype=torch.float64, device=lp.device)
    alpha[0] = lp[0, BLANK_IDX]
    alpha[1] = lp[0, z[1]]

    skip_mask = torch.zeros(S, dtype=torch.bool, device=lp.device)
    for s in range(2, S):
        if z[s] != BLANK_IDX and z[s] != z[s - 2]:
            skip_mask[s] = True
    z_t = torch.tensor(z, dtype=torch.long, device=lp.device)

    for t in range(1, T):
        stay = alpha
        step1 = torch.full_like(alpha, NEG_INF)
        step1[1:] = alpha[:-1]
        step2 = torch.full_like(alpha, NEG_INF)
        step2[2:] = torch.where(skip_mask[2:], alpha[:-2], torch.full_like(alpha[:-2], NEG_INF))
        alpha = torch.logaddexp(torch.logaddexp(stay, step1), step2) + lp[t, z_t]

    return float(torch.logaddexp(alpha[2 * L - 1], alpha[2 * L]).item())


def apply_hybrid_rule(
    greedy_text: str,
    greedy_logp: float,
    lex_word: str,
    lex_logp: float,
    tau: float,
) -> Tuple[str, float, bool]:
    """Hybrid decoding rule (Section IV-C):
    Replace greedy string y_hat with best lexicon word w' iff log P(w'|I) >= log P(y_hat|I) - tau.
    Returns (chosen_text, chosen_logp, was_replaced).
    """
    if math.isinf(tau) and tau > 0:
        return lex_word, lex_logp, (lex_word != greedy_text)
    if lex_logp >= greedy_logp - tau:
        return lex_word, lex_logp, (lex_word != greedy_text)
    return greedy_text, greedy_logp, False


def tune_tau_on_validation(
    val_greedy: Sequence[str],
    val_greedy_logp: Sequence[float],
    val_lex_words: Sequence[str],
    val_lex_logp: Sequence[float],
    val_refs: Sequence[str],
    tau_grid: Sequence[float] = (0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, float("inf")),
    seen_mask: Optional[Sequence[bool]] = None,
    mode: str = "overall_wer",
) -> Tuple[float, List[Dict]]:
    """Select tau minimizing validation WER (overall or balanced avg of seen & unseen)."""
    best_tau = tau_grid[0]
    best_obj = float("inf")
    curve = []
    for tau in tau_grid:
        preds = [
            apply_hybrid_rule(g, gl, lw, ll, tau)[0]
            for g, gl, lw, ll in zip(val_greedy, val_greedy_logp, val_lex_words, val_lex_logp)
        ]
        n = len(val_refs)
        overall_wer = sum(1 for p, r in zip(preds, val_refs) if p != r) / n * 100.0
        entry = {"tau": float("inf") if math.isinf(tau) else float(tau), "wer": overall_wer}
        obj = overall_wer
        if seen_mask is not None:
            s_pairs = [(p, r) for p, r, s in zip(preds, val_refs, seen_mask) if s]
            u_pairs = [(p, r) for p, r, s in zip(preds, val_refs, seen_mask) if not s]
            seen_wer = sum(1 for p, r in s_pairs if p != r) / len(s_pairs) * 100.0 if s_pairs else 0.0
            unseen_wer = sum(1 for p, r in u_pairs if p != r) / len(u_pairs) * 100.0 if u_pairs else 0.0
            entry["seen_wer"] = seen_wer
            entry["unseen_wer"] = unseen_wer
            if mode == "balanced_wer":
                obj = 0.5 * (seen_wer + unseen_wer)
        curve.append(entry)
        if obj < best_obj - 1e-9:
            best_obj = obj
            best_tau = tau
    return best_tau, curve
