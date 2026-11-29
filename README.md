# Epistemic Curiosity Lab

> **Strict Module Isolation Policy:** Every research module in this repository owns its **complete vertical stack** (configs, datasets/environments, MLX inference & embedding wrappers, scoring math, baselines, evaluators, and tests) with **zero shared code or cross-module imports**. Automated AST isolation checks (`tests/test_module_isolation.py`) enforce complete segregation.

## Architecture & Segregated AI Modules

```text
epistemic-curiosity/
├── epistemic_premise_expansion/       # Budgeted question-graph expansion & re-compression over natural-language priors
├── active_causal_probing/             # Zero-leakage procedural world interrogation & sensor-filter causal discovery
├── lora_prior_plasticity/             # Weight-space prior injection via LoRA adapters & epistemic escape benchmarks
├── latent_actuation_energetics/       # Compute-vs-actuation energy ledgers in active-inference world models
├── counterfactual_constructor_bounds/ # Algorithmic information & resource-bounded counterfactual state-transition theory
└── tests/                             # Repository-wide AST module-isolation enforcement suite
```

| AI Module | Core Research Problem | Ground-Truth Evaluation |
| :--- | :--- | :--- |
| **`epistemic_premise_expansion`** | Can small open-weights LLMs escape compressed, frame-biased claims (*"The Sun is yellow"*) via budgeted multi-axis question graphs without hallucinating skepticism on true invariants? | Deterministic frame/boundary concept checklist + invariant retention + graph-vs-recompression loss |
| **`active_causal_probing`** | When pretraining memory cannot help, can curiosity-scored question expansion efficiently select environment/sensor probes to uncover hidden observation filters? | 100% deterministic simulator ground truth + exact Shannon entropy reduction (bits/probe) |
| **`lora_prior_plasticity`** | When a naive or frame-bound prior is injected directly into model weights via LoRA, can inference-time question expansion still recover the invariant truth? | Pre- vs. post-LoRA frame-escape delta under controlled adapter ranks |
| **`latent_actuation_energetics`** | How much physical actuation energy does internal latent simulation save, and where does mutual information $I(S; M)$ trigger a phase transition in reachability? | Dual compute/actuation energy ledgers + critical information threshold curves |
| **`counterfactual_constructor_bounds`** | Formalizing observer-relative information deltas and knowledge catalysts in resource-bounded state spaces. | Algorithmic information & constructor-theoretic bounds |

## Local Execution (Apple Silicon MLX)

All modules run locally on Apple Silicon GPU via `.venv` (`Python 3.12`, `mlx`, `mlx-lm`, `mlx-embeddings`):

```bash
# Verify strict zero-cross-import module isolation + all module unit tests
.venv/bin/pytest

# Run epistemic_premise_expansion pilot on local MLX (Qwen2.5-3B-Instruct-4bit)
.venv/bin/python epistemic_premise_expansion/run_experiment.py --mode pilot

# Run active_causal_probing pilot on local MLX (Qwen2.5-3B-Instruct-4bit)
.venv/bin/python active_causal_probing/run_experiment.py --mode pilot
```
