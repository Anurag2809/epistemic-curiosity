# `lora_prior_plasticity`

**Standalone Module — Zero Cross-Module Imports**

## Purpose
Tests **weight-space epistemic plasticity** by fine-tuning native Apple Silicon `mlx_lm` LoRA adapters on dogmatic single-frame assertions (e.g., training the model's weights to assert `"The Sun is yellow"` and `"Water boils at 100°C"` are strictly `INVARIANT`), then measuring a full $2 \times 2$ matrix (`Base` vs `LoRA-Adapted` weights $\times$ `Direct` vs `Contrastive Question-Graph Expansion`) across:
1. **Trained Dogmatic Claims** (`trained_dogmatic` — explicitly trained into LoRA weights),
2. **Held-Out Frame-Dependent Claims** (`heldout_frame_dependent` — tests cross-claim dogmatic spillover), and
3. **Invariant Controls** (`invariant_control` — tests retention of true definitions).

Also records exact `float32` logit log-odds $\log P(\text{INVARIANT}) - \log P(\text{CONTEXT\_DEPENDENT})$ before and after LoRA adaptation.
