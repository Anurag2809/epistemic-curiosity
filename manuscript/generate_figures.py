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

    # --- Figure 1: Finding vs Using Evidence Across Two Model Families (N=24) ---
    d_qwen = json.loads((REPO_ROOT / "active_causal_probing/results/run_full_latest.json").read_text())
    d_llama = json.loads((REPO_ROOT / "active_causal_probing/results/run_full_llama3_3b_latest.json").read_text())

    def _sym_rate_from_traces(doc: dict, strat: str) -> float:
        items = doc["traces"][strat]
        hits = 0
        for it in items:
            spec = it["world_spec"]
            probes = it["trace"]["probes_executed"]
            shifted = [p for p in probes if p["observed_value"] != spec["surface_value"]]
            if shifted:
                ok = (
                    spec["world_type"] == "HIDDEN_FILTER"
                    and shifted[0]["observed_value"] == spec["true_intrinsic_value"]
                    and shifted[0]["dimension"] == spec["causal_dimension"]
                )
            else:
                ok = spec["world_type"] == "TRUE_INVARIANT"
            if ok:
                hits += 1
        return (hits / len(items)) * 100.0

    groups = [
        "Qwen2.5-3B\nUnguided",
        "Qwen2.5-3B\nNovelty+Ent+Bnd",
        "Llama-3.2-3B\nUnguided",
        "Llama-3.2-3B\nNovelty+Ent+Bnd",
    ]
    sym_bars = [
        _sym_rate_from_traces(d_qwen, "naive_llm_probes"),
        _sym_rate_from_traces(d_qwen, "hybrid_curiosity"),
        d_llama["summaries"]["naive_llm_probes"]["symbolic_rule_exact_rate"] * 100,
        d_llama["summaries"]["hybrid_curiosity_contrastive"]["symbolic_rule_exact_rate"] * 100,
    ]
    llm_bars = [
        d_qwen["summaries"]["naive_llm_probes"]["full_exact_discovery_rate"] * 100,
        d_qwen["summaries"]["hybrid_curiosity"]["full_exact_discovery_rate"] * 100,
        d_llama["summaries"]["naive_llm_probes"]["full_exact_discovery_rate"] * 100,
        d_llama["summaries"]["hybrid_curiosity_contrastive"]["full_exact_discovery_rate"] * 100,
    ]

    x1 = np.arange(len(groups))
    w1 = 0.34
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.bar(x1 - w1 / 2, sym_bars, w1, label="Symbolic Delta Rule on Same Probes (%)", color="#2b6cb0")
    ax.bar(x1 + w1 / 2, llm_bars, w1, label="Model Final Verdict on Same Probes (%)", color="#e53e3e")
    ax.set_xticks(x1)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Exact World Match (%, N=24)")
    ax.set_title(
        "Finding vs. Using Evidence (N=24): Symbolic Rule vs. Model Verdict on Identical Probes",
        pad=32,
        fontsize=10.2,
    )
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.2)
    fig.savefig(FIG_DIR / "fig1_finding_vs_using.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_finding_vs_using.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Controlled Counterfactual Dilution Curve (N=30 Hidden-Filter Worlds, 3 Models) ---
    dd = json.loads((REPO_ROOT / "counterfactual_dilution_diagnosis/results/run_live_latest.json").read_text())["models"]
    ks = [0, 1, 2, 4, 8]
    q3_m = [dd["mlx-community/Qwen2.5-3B-Instruct-4bit"]["dilution_curve"][f"k_{k}"]["llm_exact_rate"] * 100 for k in ks]
    q3_se = [dd["mlx-community/Qwen2.5-3B-Instruct-4bit"]["dilution_curve"][f"k_{k}"]["llm_se"] * 100 for k in ks]
    l3_m = [dd["mlx-community/Llama-3.2-3B-Instruct-4bit"]["dilution_curve"][f"k_{k}"]["llm_exact_rate"] * 100 for k in ks]
    l3_se = [dd["mlx-community/Llama-3.2-3B-Instruct-4bit"]["dilution_curve"][f"k_{k}"]["llm_se"] * 100 for k in ks]
    q7_m = [dd["mlx-community/Qwen2.5-7B-Instruct-4bit"]["dilution_curve"][f"k_{k}"]["llm_exact_rate"] * 100 for k in ks]
    q7_se = [dd["mlx-community/Qwen2.5-7B-Instruct-4bit"]["dilution_curve"][f"k_{k}"]["llm_se"] * 100 for k in ks]

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.axhline(100.0, color="#2f855a", linestyle="--", linewidth=1.8, label="Symbolic Delta Rule (100%)")
    ax.errorbar(ks, q7_m, yerr=q7_se, fmt="o-", color="#2b6cb0", linewidth=2.2, capsize=4, label="Qwen2.5-7B-Instruct (4-bit)")
    ax.errorbar(ks, l3_m, yerr=l3_se, fmt="s-", color="#d69e2e", linewidth=2.0, capsize=4, label="Llama-3.2-3B-Instruct (4-bit)")
    ax.errorbar(ks, q3_m, yerr=q3_se, fmt="^-", color="#c53030", linewidth=2.2, capsize=4, label="Qwen2.5-3B-Instruct (4-bit)")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Surrounding Ordinary (Non-Shifted) Readings (k)")
    ax.set_ylabel("Exact Belief-Revision Accuracy (%, N=30)")
    ax.set_ylim(-5, 108)
    ax.set_title(
        "Controlled Counterfactual Dilution: Holding the Falsifying Observation Fixed",
        pad=38,
        fontsize=10.5,
    )
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.8, columnspacing=1.3)
    fig.savefig(FIG_DIR / "fig2_counterfactual_dilution.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_counterfactual_dilution.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Natural-Language Pilot (N=20) ---
    d1 = json.loads((REPO_ROOT / "epistemic_premise_expansion/results/run_full_latest.json").read_text())["summaries"]
    labels_3 = [
        "Direct\nPrompting",
        "Chain-of-\nThought",
        "Unscored\nExpansion",
        "Semantic\nNovelty",
        "Novelty + Entropy\n+ Boundary",
    ]
    keys_3 = ["direct", "cot", "naive_explosion", "option_b_only", "hybrid_emergent"]
    escape = [d1[k]["frame_escape_rate"] * 100 for k in keys_3]
    inv_ret = [d1[k]["invariant_retention_rate"] * 100 for k in keys_3]
    graph_rec = [d1[k]["context_graph_concept_recall"] * 100 for k in keys_3]

    x3 = np.arange(len(labels_3))
    w3 = 0.25
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.bar(x3 - w3, escape, w3, label="Observed-Truth Escape (%)", color="#2b6cb0")
    ax.bar(x3, inv_ret, w3, label="Universal-Truth Retention (%)", color="#2f855a")
    ax.bar(x3 + w3, graph_rec, w3, label="Graph Boundary Recall (%)", color="#d69e2e")
    ax.set_xticks(x3)
    ax.set_xticklabels(labels_3)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        "Natural-Language Pilot (N=20): Selective Escape vs. Chain-of-Thought Over-Doubt",
        pad=32,
        fontsize=10.3,
    )
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.8, columnspacing=1.1)
    fig.savefig(FIG_DIR / "fig3_natural_language_pilot.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_natural_language_pilot.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: LoRA Weight-Space Capture Curve (0, 10, 25, 50 steps) ---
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
        "Weight-Space Adaptation: Rapid Log-Odds Surge and Question Corruption",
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
    fig.savefig(FIG_DIR / "fig4_lora_capture.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_lora_capture.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Generated v2 collision-free figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
