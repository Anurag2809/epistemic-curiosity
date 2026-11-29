# `epistemic_premise_expansion`

**Standalone Module — Zero Cross-Module Imports**

## Purpose
Evaluates **Budgeted Epistemic Question Explosion & Re-Compression** on short, compressed natural-language premises (`FrameShiftBench`). Tests whether small local open-weights models (`Qwen2.5-3B-Instruct-4bit` + `all-MiniLM-L6-v2-4bit` on Apple Silicon MLX) can escape frame-biased priors (*"The Sun is yellow"*) without hallucinating skepticism on genuinely invariant controls (*"Pure gold has atomic number 79"*).

## Input -> Output Contract
* **Input:** Short 3–10 word claim, token budget $B$, strategy (`direct`, `cot`, `naive_explosion`, `option_b_only`, `option_a_only`, `option_c_only`, `hybrid_fixed`, `hybrid_emergent`), and `forced_prior` toggle.
* **Output:** JSON `PremiseExpansionTrace` containing the full question-answer graph, accepted/rejected emergent inquiry axes, token budget accounting, re-compressed `verdict` (`INVARIANT` vs `CONTEXT_DEPENDENT`), `refined_claim`, `boundary_conditions`, and failure-mode diagnostics (`missed_boundary`, `false_positive_skepticism`, `recompression_loss`).
