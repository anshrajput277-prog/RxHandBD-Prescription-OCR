"""Generate publication-quality figures reproducing Figs. 1–4 + training/confusion plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .data_utils import discover_and_extract_dataset


plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
})


def generate_all_figures(data_dir: Path = Path("data"), out_dir: Path = Path("outputs")) -> List[Path]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    with open(out_dir / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    runs = {}
    for p in sorted((out_dir / "runs").glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            r = json.load(f)
        runs[r["run_name"]] = r

    main_runs = [v for k, v in runs.items() if k.startswith("random_seed")]

    # Fig 1: Randomly sampled test images
    try:
        _, test_df, _ = discover_and_extract_dataset(data_dir)
        rng = np.random.default_rng(7)
        picks = rng.choice(len(test_df), size=min(8, len(test_df)), replace=False)
        fig, axes = plt.subplots(2, 4, figsize=(11, 4.4))
        for ax, idx in zip(axes.flat, picks):
            row = test_df.iloc[int(idx)]
            im = Image.open(row["path"]).convert("L")
            ax.imshow(im, cmap="gray")
            ax.set_title(f"{row['id']}: {row['label']}", fontsize=9)
            ax.axis("off")
        fig.suptitle("Randomly Sampled RxHandBD Test Images (Seed 7)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        p1 = fig_dir / "fig1_samples.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        saved.append(p1)
    except Exception as e:
        print(f"[plots] Skipping fig1: {e}")

    # Fig 2: Test WER by decoder (Seen / Unseen / All) with ±1 SD error bars
    if "table4_decoders" in summary:
        t4 = summary["table4_decoders"]
        labels = ["Greedy\n(open)", "Forced\nlexicon", "Hybrid\nlexicon", "Forced\nformul.*", "Hybrid\nformul.*"]
        keys = ["greedy", "forced_training", "hybrid_training", "forced_formulary", "hybrid_formulary"]
        seen_m = [t4[k]["seen_wer"]["mean"] for k in keys]
        seen_s = [t4[k]["seen_wer"]["std"] for k in keys]
        unseen_m = [t4[k]["unseen_wer"]["mean"] for k in keys]
        unseen_s = [t4[k]["unseen_wer"]["std"] for k in keys]
        all_m = [t4[k]["all_wer"]["mean"] for k in keys]
        all_s = [t4[k]["all_wer"]["std"] for k in keys]

        x = np.arange(len(labels))
        w = 0.25
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(x - w, seen_m, w, yerr=seen_s, capsize=3, label="Seen words", color="#2B7BBA")
        ax.bar(x, unseen_m, w, yerr=unseen_s, capsize=3, label="Unseen words", color="#E6862E")
        ax.bar(x + w, all_m, w, yerr=all_s, capsize=3, label="All test words", color="#2A9D8F")
        ax.set_ylabel("Word error rate (%)")
        ax.set_ylim(0, 110)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False)
        fig.tight_layout()
        p2 = fig_dir / "fig2_decoder_wer.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2)

    # Fig 3: Replacement margin tau sensitivity
    if "tau_test_curve_mean" in summary:
        curve = summary["tau_test_curve_mean"]
        tau_labels = [str(int(c["tau"])) if c["tau"] != "inf" else "∞" for c in curve]
        x = np.arange(len(tau_labels))
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        ax.plot(x, [c["seen_wer"]["mean"] for c in curve], "o-", color="#2B7BBA", label="Seen words")
        ax.plot(x, [c["unseen_wer"]["mean"] for c in curve], "o-", color="#E6862E", label="Unseen words")
        ax.plot(x, [c["all_wer"]["mean"] for c in curve], "o-", color="#2A9D8F", label="All test words")
        ax.set_xticks(x)
        ax.set_xticklabels(tau_labels)
        ax.set_xlabel("Replacement margin τ (nats)")
        ax.set_ylabel("Test WER (%)")
        ax.set_ylim(38, 103)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False)
        fig.tight_layout()
        p3 = fig_dir / "fig3_tau_sensitivity.png"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3)

    # Fig 4: Risk-coverage curve (Greedy vs Hybrid)
    if main_runs:
        grid = np.linspace(10, 100, 50)
        g_interp, h_interp = [], []
        for r in main_runs:
            rcg = r["selective_prediction"]["rc_greedy"]
            rch = r["selective_prediction"]["rc_hybrid"]
            g_interp.append(np.interp(grid, rcg["coverage"], rcg["risk"]))
            h_interp.append(np.interp(grid, rch["coverage"], rch["risk"]))
        g_mean = np.mean(g_interp, axis=0)
        h_mean = np.mean(h_interp, axis=0)
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        ax.plot(grid, g_mean, color="#2B7BBA", linewidth=2, label="Greedy output, mean character confidence")
        ax.plot(grid, h_mean, color="#E6862E", linewidth=2, label="Hybrid output, CTC log-probability")
        ax.invert_xaxis()
        ax.set_xlabel("Coverage: words accepted without review (%)")
        ax.set_ylabel("Error among accepted (%)")
        ax.set_ylim(0, 85)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", frameon=True)
        fig.tight_layout()
        p4 = fig_dir / "fig4_risk_coverage.png"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        saved.append(p4)

    # Fig 5: Training curves (Val CER across epochs for all runs)
    if runs:
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        for name, r in runs.items():
            eps = [h["epoch"] for h in r["history"]]
            vc = [h["val_cer"] for h in r["history"]]
            ls = "--" if "aug" in name or "id_block" in name else "-"
            ax.plot(eps, vc, linestyle=ls, linewidth=1.8, label=name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation CER (%)")
        ax.set_title("Validation CER Convergence Across Runs")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True, fontsize=8.5)
        fig.tight_layout()
        p5 = fig_dir / "fig5_training_curves.png"
        fig.savefig(p5, bbox_inches="tight")
        plt.close(fig)
        saved.append(p5)

    # Fig 6: Top character confusions (seed 0)
    seed0 = runs.get("random_seed0")
    if seed0 and seed0["error_analysis"]["edit_breakdown"]["top_confusions"]:
        confs = seed0["error_analysis"]["edit_breakdown"]["top_confusions"][:15]
        labels = [f"{c['gold']}→{c['pred']}" for c in confs][::-1]
        counts = [c["count"] for c in confs][::-1]
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.barh(labels, counts, color="#C8553D")
        ax.set_xlabel("Count (test set, seed 0)")
        ax.set_title("Top 15 Character Substitutions (Gold → Predicted)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        p6 = fig_dir / "fig6_top_confusions.png"
        fig.savefig(p6, bbox_inches="tight")
        plt.close(fig)
        saved.append(p6)

    print(f"[plots] Generated {len(saved)} figures in {fig_dir}")
    return saved


if __name__ == "__main__":
    generate_all_figures()


    # Fig 7: Generalization gap between seen and unseen words
    if "table4_decoders" in summary:
        t4 = summary["table4_decoders"]

        labels = [
            "Greedy",
            "Forced Lexicon",
            "Hybrid Lexicon",
            "Forced Formulary",
            "Hybrid Formulary"
        ]

        keys = [
            "greedy",
            "forced_training",
            "hybrid_training",
            "forced_formulary",
            "hybrid_formulary"
        ]

        seen_wer = [t4[k]["seen_wer"]["mean"] for k in keys]
        unseen_wer = [t4[k]["unseen_wer"]["mean"] for k in keys]

        gaps = [
            unseen - seen
            for seen, unseen in zip(seen_wer, unseen_wer)
        ]

        fig, ax = plt.subplots(figsize=(9, 4.8))

        bars = ax.barh(labels, gaps, color="#E6862E")

        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Unseen Word Error Penalty (percentage points)")
        ax.set_title("Generalization Gap: Seen vs Unseen Medicine Names")
        ax.grid(axis="x", alpha=0.3)

        for bar, gap in zip(bars, gaps):
            ax.text(
                gap + (0.5 if gap >= 0 else -0.5),
                bar.get_y() + bar.get_height() / 2,
                f"{gap:+.2f}",
                va="center",
                ha="left" if gap >= 0 else "right"
            )

        fig.tight_layout()

        p7 = fig_dir / "fig7_generalization_gap.png"
        fig.savefig(p7, bbox_inches="tight")
        plt.close(fig)

        saved.append(p7)
