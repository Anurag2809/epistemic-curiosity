# `counterfactual_dilution_diagnosis`

**Standalone Module — Zero Cross-Module Imports**

## Objective
Isolates **when and why** language models fail to revise a starting claim despite possessing decisive falsifying evidence. Holding gathered evidence strictly fixed across $N=30$ filtered synthetic worlds and $N=6$ invariant control worlds, each model receives either the single decisive contradicting observation alone ($k=0$) or the exact same contradicting observation surrounded by $k \in \{1, 2, 4, 8\}$ ordinary non-shifted observations (plus position ablations `first`, `middle`, `last` at $k=4$), evaluated across multiple model families and parameter scales (`Qwen2.5-3B-Instruct-4bit`, `Llama-3.2-3B-Instruct-4bit`, `Qwen2.5-7B-Instruct-4bit`) alongside a 1-line deterministic symbolic delta rule.
