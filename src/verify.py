"""Unit sanity checks: CRNN parameter count & exact CTC forward vs PyTorch ctc_loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .decoding import BLANK_IDX, CharVocab, ExactCTCLexiconScorer, exact_ctc_log_prob_string
from .model import CRNN, count_parameters


def run_checks() -> None:
    model = CRNN(num_classes=69)
    n_params = count_parameters(model)
    x = torch.randn(2, 1, 48, 192)
    lp = model(x)
    print(f"[CHECK] CRNN output: {tuple(lp.shape)} | params: {n_params:,} ({n_params/1e6:.2f}M)")
    assert lp.shape == (48, 2, 69), f"Unexpected shape: {lp.shape}"
    assert 2_200_000 <= n_params <= 2_260_000, f"Expected ~2.23M params, got {n_params}"

    # Verify exact CTC forward algorithm matches PyTorch F.ctc_loss
    torch.manual_seed(0)
    T, C = 48, 12
    chars = list("abcdeNox20 ")
    vocab = CharVocab(chars)
    logits = torch.randn(T, C)
    log_probs = torch.log_softmax(logits, dim=-1)

    words = ["abc", "aabb", "Nex20", "ooo", "d e", "a"]
    scorer = ExactCTCLexiconScorer(words, vocab, device=torch.device("cpu"))
    vec_scores = scorer.score_all(log_probs)

    for w, vs in zip(scorer.enc_words, vec_scores.tolist()):
        enc = vocab.encode(w)
        single = exact_ctc_log_prob_string(log_probs, w, vocab)
        ref = -float(F.ctc_loss(
            log_probs.unsqueeze(1),
            torch.tensor(enc, dtype=torch.long),
            torch.tensor([T], dtype=torch.long),
            torch.tensor([len(enc)], dtype=torch.long),
            blank=BLANK_IDX,
            reduction="none",
            zero_infinity=False,
        ).item())
        err_vec = abs(vs - ref)
        err_sgl = abs(single - ref)
        print(f"  word={w!r:8s} ref={ref:.5f} vec={vs:.5f} (Δ={err_vec:.2e}) single={single:.5f} (Δ={err_sgl:.2e})")
        assert err_vec < 1e-4, f"Vectorized CTC mismatch for {w}: {vs} vs {ref}"
        assert err_sgl < 1e-4, f"Single CTC mismatch for {w}: {single} vs {ref}"

    print("[CHECK] ALL SANITY CHECKS PASSED!")


if __name__ == "__main__":
    run_checks()
