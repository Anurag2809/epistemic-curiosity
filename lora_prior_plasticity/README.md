# `lora_prior_plasticity`

**Standalone Module — Zero Cross-Module Imports**

## Objective
Test weight-space epistemic plasticity by injecting single-frame or naive priors (e.g., training corpora asserting `"The Sun is strictly yellow"` or synthetic single-frame laws) directly into quantized open-weights models via `mlx_lm` LoRA adapters, then measuring whether inference-time premise expansion escapes or reinforces the adapted weights across varying LoRA ranks ($r \in \{4, 8, 16\}$) and training steps.
