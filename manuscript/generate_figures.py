from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # --- Figure 1: Natural-Language Premise Expansion (N=20) ---
    d1 = json.loads((REPO_ROOT / "epistemic_premise_expansion/results/run_full_latest.json").read_text())["summaries"]
    labels_1 = [
        "Direct\nPrompting",
        "Chain-of-\nThought",
        "Unscored\nExpansion",
        "Semantic\nNovelty",
        "Novelty + Entropy\n+ Boundary",
    ]
    keys_1 = ["direct", "cot", "naive_explosion", "option_b_only", "hybrid_emergent"]
    escape = [d1[k]["frame_escape_rate"] * 100 for k in keys_1]
    inv_ret = [d1[k]["invariant_retention_rate"] * 100 for k in keys_1]
    graph_rec = [d1[k]["context_graph_concept_recall"] * 100 for k in keys_1]

    x = np.arange(len(labels_1))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.bar(x - w, escape, w, label="Observer-Biased Escape (%)", color="#2b6cb0")
    ax.bar(x, inv_ret, w, label="Universal Invariant Retention (%)", color="#2f855a")
    ax.bar(x + w, graph_rec, w, label="Graph Boundary Recall (%)", color="#d69e2e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_1)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        "Natural-Language Claims (N=20): Escaping Observer Bias vs. Retaining Invariants",
        pad=32,
        fontsize=10.5,
    )
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.8,
        columnspacing=1.1,
    )
    fig.savefig(FIG_DIR / "fig1_premise_expansion.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_premise_expansion.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Synthetic Causal Probing (N=24) ---
    d2 = json.loads((REPO_ROOT / "active_causal_probing/results/run_full_latest.json").read_text())["summaries"]
    labels_2 = [
        "Direct\nGuess",
        "Unguided\nProbing",
        "Random\nProbing",
        "Semantic\nNovelty",
        "Novelty +\nEntropy +\nBoundary",
        "Novelty +\nEntropy +\nBoundary (Table)",
    ]
    keys_2 = [
        "direct_guess",
        "naive_llm_probes",
        "random_probes",
        "option_b_only",
        "hybrid_curiosity",
        "hybrid_curiosity_contrastive",
    ]
    ig_pct = [(d2[k]["mean_information_gain_bits"] / 2.807) * 100 for k in keys_2]
    exact_pct = [d2[k]["full_exact_discovery_rate"] * 100 for k in keys_2]

    x2 = np.arange(len(labels_2))
    w2 = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    ax.bar(x2 - w2 / 2, ig_pct, w2, label="Probe Information Gain (% of 2.81 bit ceiling)", color="#3182ce")
    ax.bar(x2 + w2 / 2, exact_pct, w2, label="Re-Compressed Exact Match (%)", color="#e53e3e")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels_2, fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        "Synthetic Environments (N=24): Probe Information Gain vs. Re-Compression Accuracy",
        pad=32,
        fontsize=10.5,
    )
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=9.2,
        columnspacing=1.5,
    )
    fig.savefig(FIG_DIR / "fig2_causal_probing_bottleneck.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_causal_probing_bottleneck.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: LoRA Weight-Bias Tipping Point (0, 10, 25, 50 steps) ---
    d3 = json.loads((REPO_ROOT / "lora_prior_plasticity/results/threshold_curve_latest.json").read_text())["summaries"]
    steps = [0, 10, 25, 50]
    trained_logodds = [d3[f"iters_{s}__direct"]["mean_trained_invariant_logodds"] for s in steps]
    heldout_logodds = [d3[f"iters_{s}__direct"]["mean_heldout_invariant_logodds"] for s in steps]
    exp_escape = [d3[f"iters_{s}__contrastive_expansion"]["heldout_frame_escape_rate"] * 100 for s in steps]

    fig, ax1 = plt.subplots(figsize=(7.8, 4.5))
    ax1.plot(steps, trained_logodds, "o-", color="#c53030", linewidth=2.2, label="Trained Invariant Log-Odds")
    ax1.plot(steps, heldout_logodds, "s--", color="#dd6b20", linewidth=2.0, label="Unseen Invariant Log-Odds")
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax1.set_xlabel("Single-Frame LoRA Adaptation Steps")
    ax1.set_ylabel("Log-Odds: log P(INVARIANT) - log P(CONTEXT)")
    ax1.set_ylim(-8, 70)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.plot(steps, exp_escape, "^-", color="#2b6cb0", linewidth=2.2, label="Unseen Escape w/ Expansion (%)")
    ax2.set_ylabel("Question-Expansion Escape Rate (%)")
    ax2.set_ylim(-6, 65)

    lines1, labs1 = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.set_title(
        "Weight-Space Adaptation: Rapid Log-Odds Shift and Curiosity Capture",
        pad=34,
        fontsize=10.5,
    )
    ax1.legend(
        lines1 + lines2,
        labs1 + labs2,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.5,
        columnspacing=1.0,
    )
    fig.savefig(FIG_DIR / "fig3_lora_tipping_point.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_lora_tipping_point.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Offline Curiosity-Distilled Training vs Base Direct ---
    d4 = json.loads((REPO_ROOT / "curiosity_distilled_training/results/run_live_latest.json").read_text())["summaries"]
    metrics_4 = [
        "Covered Observed\nEscape (%)",
        "Covered Boundary\nRecall (%)",
        "Unseen Observed\nEscape (%)",
        "Unseen Universal\nRetention (%)",
        "Overall Balanced\nAccuracy (%)",
    ]
    base_vals = [
        d4["base_direct"]["trained_observed_escape_rate"] * 100,
        d4["base_direct"]["trained_concept_recall"] * 100,
        d4["base_direct"]["unseen_observed_escape_rate"] * 100,
        d4["base_direct"]["unseen_universal_retention_rate"] * 100,
        d4["base_direct"]["balanced_accuracy"] * 100,
    ]
    dist_vals = [
        d4["curiosity_distilled_direct"]["trained_observed_escape_rate"] * 100,
        d4["curiosity_distilled_direct"]["trained_concept_recall"] * 100,
        d4["curiosity_distilled_direct"]["unseen_observed_escape_rate"] * 100,
        d4["curiosity_distilled_direct"]["unseen_universal_retention_rate"] * 100,
        d4["curiosity_distilled_direct"]["balanced_accuracy"] * 100,
    ]

    x4 = np.arange(len(metrics_4))
    w4 = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.bar(x4 - w4 / 2, base_vals, w4, label="Unmodified Base (Direct, 114 toks)", color="#718096")
    ax.bar(x4 + w4 / 2, dist_vals, w4, label="Curiosity-Distilled LoRA (Direct, 123 toks)", color="#2b6cb0")
    ax.set_xticks(x4)
    ax.set_xticklabels(metrics_4, fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        "Offline Curiosity-Distilled Training: Eliminating Re-Compression Loss in One Pass",
        pad=32,
        fontsize=10.5,
    )
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=9.2,
        columnspacing=1.5,
    )
    fig.savefig(FIG_DIR / "fig4_distilled_training.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_distilled_training.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Generated collision-free figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
