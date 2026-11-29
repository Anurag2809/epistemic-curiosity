# Epistemic Question Expansion in Small Language Models: Counterfactual Dilution Between Finding and Using Evidence

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24663523.svg)](https://doi.org/10.5281/zenodo.24663523)

**Author:** Shanmukha Anurag Sajja ([ORCID: 0009-0003-5822-8227](https://orcid.org/0009-0003-5822-8227))  
**Paper (`v2` PDF):** [`manuscript/main.pdf`](manuscript/main.pdf) · **Markdown:** [`manuscript/MANUSCRIPT.md`](manuscript/MANUSCRIPT.md)  
**Preprint (Master DOI):** https://doi.org/10.5281/zenodo.24663523 · **`v2.0.0` DOI:** https://doi.org/10.5281/zenodo.24664576

---

## Core Finding

Across simulated experimental sandboxes (`HiddenLensWorld`, $N=24$), ranking candidate probes by **Semantic Novelty, Predictive Entropy, and Boundary Sensitivity** uncovers **17 of 18** hidden environmental filters on `Qwen2.5-3B-Instruct` (`23/24 [95.8%]` exact match under a 1-line deterministic delta rule) and **15 of 18** on `Llama-3.2-3B-Instruct` (`21/24 [87.5%]` symbolic rule)—yet the models' own final verdicts reach only **8/24 (33.3%)** and **10/24 (41.7%)** on the exact same probes.

Holding gathered evidence fixed across $N=30$ filtered worlds isolates **when** this failure occurs (**Counterfactual Dilution**):
* `Qwen2.5-7B-Instruct` (4-bit) achieves **30/30 (100.0%)** accuracy when shown a contradicting observation alone ($k=0$), yet drops to **10/30 (33.3%)** (`63.3%` reversion to the starting claim) when surrounded by $k=8$ ordinary non-shifted readings.
* `Qwen2.5-3B-Instruct` (4-bit) drops from **6/30 (20.0%)** at $k=0$ to **0/30 (0.0%)** (`100.0%` reversion) by $k=4$.

---

## Repository Modules & Raw Experimental Traces

Every experiment is implemented as an independent Python package (zero cross-module imports, verified by `tests/test_module_isolation.py`) with full prompts, test cases, and raw JSON traces committed under each module's `results/` folder:

| Module | Experiment | Saved Raw Traces |
| :--- | :--- | :--- |
| [`active_causal_probing/`](active_causal_probing/) | 24-world interactive probing + Symbolic Rule vs. Model Verdict (`Qwen2.5-3B` & `Llama-3.2-3B`) | [`run_full_latest.json`](active_causal_probing/results/run_full_latest.json), [`run_full_llama3_3b_latest.json`](active_causal_probing/results/run_full_llama3_3b_latest.json) |
| [`counterfactual_dilution_diagnosis/`](counterfactual_dilution_diagnosis/) | Controlled fixed-evidence dilution sweep ($k \in \{0, 1, 2, 4, 8\}$ + position ablations across `Qwen2.5-3B`, `Llama-3.2-3B`, `Qwen2.5-7B`) | [`run_live_latest.json`](counterfactual_dilution_diagnosis/results/run_live_latest.json) |
| [`epistemic_premise_expansion/`](epistemic_premise_expansion/) | 20-claim natural-language pilot (`FrameShiftBench`: 14 Observed Truths + 6 Universal Truths) | [`run_full_latest.json`](epistemic_premise_expansion/results/run_full_latest.json) |
| [`lora_prior_plasticity/`](lora_prior_plasticity/) | Single-frame LoRA adaptation curve (`0, 10, 25, 50` steps) | [`threshold_curve_latest.json`](lora_prior_plasticity/results/threshold_curve_latest.json) |
| [`curiosity_distilled_training/`](curiosity_distilled_training/) | Offline frame-explicit LoRA fine-tuning boundary check ($N=14$) | [`run_live_latest.json`](curiosity_distilled_training/results/run_live_latest.json) |

---

## Reproducing Tables, Figures & PDFs

```bash
# Run unit & module-isolation tests, regenerate Figures 1-4 from raw JSON traces, and compile PDFs
./reproduce_all.sh

# Re-run live Apple Silicon MLX benchmarks from scratch
.venv/bin/python counterfactual_dilution_diagnosis/run_experiment.py --mode live
.venv/bin/python active_causal_probing/run_experiment.py --mode full
.venv/bin/python active_causal_probing/run_experiment.py --mode full --model-id mlx-community/Llama-3.2-3B-Instruct-4bit --output-suffix _llama3_3b
.venv/bin/python epistemic_premise_expansion/run_experiment.py --mode full --max-expansions 3
.venv/bin/python lora_prior_plasticity/run_threshold_curve.py
.venv/bin/python curiosity_distilled_training/run_experiment.py --mode live --iters 50
```
