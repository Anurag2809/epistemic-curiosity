# `active_causal_probing`

**Standalone Module — Zero Cross-Module Imports**

## Purpose
Tests **epistemic question explosion & curiosity-guided probing** in procedural, zero-pretraining-leakage synthetic worlds (`HiddenLensWorld`). Because entities (`Krelon`, `Thalor`, `Vexor`, ...) and hidden observation filters are randomly generated per seed, pretrained memorization provides zero advantage.

## Objective Evaluation (Zero LLM Judge)
Every episode is graded 100% deterministically against simulator ground truth:
* Exact discovery of `world_type` (`HIDDEN_FILTER` vs `TRUE_INVARIANT`), `true_intrinsic_value`, and `causal_dimension`.
* Exact Bayesian **Information Gain (bits)** and **bits per probe** across the 7-hypothesis posterior space.
* Failure taxonomy: `redundant_probe_fixation`, `unprobed_causal_dimension`, `false_positive_filter_hallucination`, and `recompression_synthesis_error`.
