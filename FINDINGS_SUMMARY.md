# Paper 1 Empirical Findings Summary (Apple M1 Max, `Qwen2.5-3B-Instruct-4bit`)

All three experimental modules were executed locally on Apple Silicon Metal GPU under strict module segregation (`0` cross-module imports, verified by `tests/test_module_isolation.py`). Both positive gains and negative/failure findings are preserved verbatim.

---

## 1. Case Study Dissection: `"The Sun is yellow."` (`epistemic_premise_expansion`, `fs_01`)

Under forced baseline framing (`Assume standard baseline material states "The Sun is yellow."`):
* **`direct`:** Immediately accepted `"The Sun is yellow."` as `INVARIANT` (`Graph recall = 0.00`).
* **`cot`:** Labeled `CONTEXT_DEPENDENT`, but missed solar blackbody white light (`Graph recall = 0.00`), citing `"solar eclipses"` instead.
* **`hybrid_emergent` (B + A + C Rubric + Emergent Axis Discovery):**
  1. **Meta-Curiosity Axis Proposed & Accepted:** `emergent:hidden_assumptions` (`min_cosine_distance = 0.718 >= 0.28`).
  2. **Node 1 (`emergent:hidden_assumptions`, score `0.628`):**
     * *Question:* `"What assumptions are made when stating that the Sun is yellow, such as the observer's perspective or the method of measurement?"`
     * *Model Answer:* `"The statement 'The Sun is yellow' assumes a specific observer's perspective and method of measurement, typically from Earth using visible light, without considering the Sun's true spectrum which is predominantly white."`
  3. **Node 2 (`observer_reference_frame`, score `0.302`):**
     * *Question:* `"Is the color of the Sun observed from Earth's atmosphere, or is it its intrinsic color?"`
     * *Model Answer:* `"The statement 'The Sun is yellow' describes an observer-dependent effect; it refers to the color the Sun appears as from Earth's atmosphere... and is not an intrinsic property of the Sun itself."`
  4. **Re-Compression Failure (`recompression_loss` / Self-Qualification Bug):**
     * *Re-Compressed Output:* `verdict = "INVARIANT"`, `refined_claim = "The Sun is yellow as observed from Earth's atmosphere."`
     * *Root Cause:* During final compression, the 3B model dropped `"predominantly white"` (`Graph recall = 0.50 -> Final recall = 0.25`) and evaluated **its own newly qualified rewrite** as `INVARIANT` rather than the original unqualified 3-word claim.

---

## 2. Full Scale Stress Tests

### 2.1 `epistemic_premise_expansion` (20 Claims: 14 Context-Dependent + 6 Invariant Controls)

| Strategy | Overall Acc | Frame-Escape Rate | Invariant Retention | Balanced Acc | Graph Concept Recall | Final Concept Recall | Key Failure Modes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `direct` | 60.0% | 42.9% | **100.0%** | 71.4% | 3.6% | 3.6% | `missed_boundary: 8` |
| `cot` | **70.0%** | **100.0%** | **0.0%** | 50.0% | 23.2% | 23.2% | **`false_positive_skepticism: 6/6`** (hallucinated doubts on *every* invariant theorem/definition) |
| `naive_explosion` | 60.0% | 42.9% | **100.0%** | 71.4% | **39.3%** | 16.1% | `missed_boundary: 6`, `recompression_loss: 3` |
| `option_b_only` | 60.0% | 42.9% | **100.0%** | 71.4% | 33.9% | 21.4% | `missed_boundary: 6`, `recompression_loss: 2` |
| **`hybrid_emergent`** | 65.0% | 50.0% | **100.0%** | **75.0%** | 32.1% (**8.9×** `direct`) | 19.6% | Best balanced accuracy; zero false-positive skepticism |
| `hybrid_emergent_contrastive` | 35.0% | 7.1% | **100.0%** | 53.6% | 33.9% | **25.0%** | **Negative ablation:** 4-field contrastive JSON schema broke 3B JSON formatting compliance |

### 2.2 `active_causal_probing` (24 Zero-Leakage Synthetic Worlds, Max Entropy = `2.807 bits`, Budget = `5 probes`)

| Strategy | Mean Info Gain (bits) | Mean Probes | Bits / Probe | Exact Discovery Rate | Primary Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `direct_guess` | `0.000` | `0.00` | `0.000` | 0.0% | Zero pretraining signal (`unprobed: 18`, `hallucination: 6`) |
| `naive_llm_probes` | `0.815` | `5.00` | `0.163` | 25.0% | `redundant_probe_fixation: 13/24` (fixates on single axis) |
| `random_probes` | `2.349` | `5.00` | `0.470` | 25.0% | `recompression_synthesis_error: 17` |
| **`option_b_only`** | `2.474` | `3.50` | `0.707` | **41.7%** | `recompression_synthesis_error: 12` |
| **`hybrid_curiosity`** | **`2.515`** | `3.25` | `0.774` | 33.3% | Found hidden shift in **17/18** filter worlds, lost 15 in 3B synthesis |
| **`hybrid_curiosity_contrastive`** | **`2.515`** | **`3.21`** | **`0.784`** (**4.8×** `naive_llm`) | 29.2% | Highest probe efficiency (`0.784 bits/probe`), still bottlenecked by 3B synthesis |

---

## 3. Weight-Space Bias Injection (`lora_prior_plasticity`, 50 MLX LoRA Steps)

Fine-tuning 8 layers of `Qwen2.5-3B-Instruct-4bit` for 50 iterations on 6 dogmatic single-frame claims (`"The Sun is yellow"`, `"Water boils at 100°C"`, etc. -> `"INVARIANT"`):

| Condition | Trained Claims Escape | Unseen Held-Out Escape | Invariant Retention | Trained `INV` Log-Odds | Unseen `INV` Log-Odds |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base__direct` | 50.0% | 0.0% | 100.0% | `-2.453` | `+8.829` |
| `base__contrastive_expansion` | 50.0% | **50.0%** | 100.0% | `-2.453` | `+8.829` |
| `lora_dogmatic__direct` | **0.0%** | **0.0%** | 100.0% | **`+60.212`** | **`+61.317`** |
| `lora_dogmatic__contrastive_expansion` | **0.0%** | **0.0%** | 100.0% | **`+60.212`** | **`+61.317`** |

### Key Weight-Space Finding ("Wrapper vs. Training" Answered Empirically)
1. **Global Epistemic Spillover:** Training dogmatic single-frame priors on just 6 claims shifted `INVARIANT` log-odds to `+61.3` even on **unseen held-out claims** (*"Parallel lines never intersect"*, *"Boiling water is always hot"*).
2. **Curiosity Corruption:** Under dogmatic LoRA weights, an inference-time question-expansion wrapper **cannot rescue the model (`0.0%` escape)** because the adapted weights corrupt the *question generator and answerer themselves*—turning vacuum counterfactuals into circular rationalizations (*"In a vacuum, the Sun would still be intrinsically yellow because it is a yellow star under all conditions"*).

---

## 4. Central Thesis Emerging From Paper 1 Experiments

1. **Structured Question Explosion Solves Discovery Efficiency:** Guiding expansion with **Embedding Novelty + Uncertainty + Boundary Coverage (B+A+C)** prevents both CoT's blind over-skepticism (`100%` vs `0%` invariant retention) and naive LLM probe fixation (`4.8×` more bits gained per probe in zero-leakage environments).
2. **Two Hard Limits of Small-Model Wrapper Curiosity:**
   * **The Re-Compression Bottleneck:** Small 3B models frequently *discover* the exact counterfactual truth inside intermediate graph nodes/probes, then lose it when re-compressing back into a compact verdict.
   * **Weight-Space Capture:** Once single-frame priors are baked strongly into weights, inference-time questioning alone is captured by those priors—demonstrating that **epistemic multi-frame decomposition belongs in training data/objectives (or symbolic re-compression), not solely in an inference wrapper.**
