# Dual-Publication Guide: Publishing Both Fast (Workshop/arXiv) and Full Archival Journal

> **Important Academic Rule:** You cannot submit the exact same archival paper to two archival journals at once (that violates dual-submission rules). **However**, Computer Science and AI have a standard, completely ethical **two-stage path** that lets you publish **both** a fast short paper and a complete archival journal paper legitimately:

---

## Stage 1 — Immediate Release: `arXiv` Preprint + Non-Archival Workshop (~Now)

1. **Upload to Overleaf & Compile PDF:**
   * Zip or upload `manuscript/main.tex` plus the `manuscript/figures/` folder to [Overleaf](https://www.overleaf.com).
   * Compile with `pdfLaTeX` to verify the 6-page layout and vector PDF figures (`fig1_premise_expansion.pdf`, `fig2_causal_probing_bottleneck.pdf`, `fig3_lora_tipping_point.pdf`).
2. **Post Timestamped Preprint on `arXiv`:**
   * Primary category: **`cs.AI`** (Artificial Intelligence) or **`cs.CL`** (Computation and Language).
   * Establishes immediate public priority on your **Re-Compression Bottleneck** and **Weight-Space Curiosity Capture** findings while keeping your code repo private until you choose to open-source it.
3. **Submit to a *Non-Archival* Workshop:**
   * Target NeurIPS / ICLR / ICML / EMNLP workshops on **Test-Time Compute**, **World Models**, **Small Language Models**, or **Epistemic Uncertainty**.
   * **Why non-archival workshops matter:** Non-archival workshops peer-review and present your paper, **and explicitly allow you to submit an expanded version to a full archival journal afterward.**

---

## Stage 2 — Expanded Archival Journal Paper (*TMLR* / *Entropy* / *Minds and Machines*)

Once Stage 1 is posted, add at least **30%+ new empirical material** (standard academic threshold for extended journal versions, citing your Stage 1 workshop/preprint transparently):

1. **Cross-Model & Scale Sweep:** Run the existing segregated modules on `Llama-3.2-3B-Instruct-4bit` and `Qwen2.5-7B-Instruct-4bit` (already supported by changing `--model` / config YAML) to test whether `7B` scale resolves the 3B re-compression bottleneck.
2. **Expanded Benchmark (`N=100+` claims & `N=100` worlds across 3 random seeds):** Add confidence intervals (`mean ± std`).
3. **Training-Data Cure Experiment (Closing the Loop!):** Take the Question Graphs generated in Module 1, distill them into frame-explicit training pairs (*"The Sun emits white light in space and appears yellow through Earth's atmosphere"*), fine-tune a clean LoRA adapter on *those* expanded pairs, and show that **curiosity-generated training data cures single-frame bias**.
4. **Submit to *Transactions on Machine Learning Research (TMLR)*:**
   * Rolling year-round submissions, double-blind peer review, explicit mandate to **accept rigorous negative findings and diagnostic studies** regardless of hype!
