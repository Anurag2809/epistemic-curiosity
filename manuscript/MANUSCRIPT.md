# Epistemic Question Expansion in Small Language Models: Discovery Gains, Re-Compression Loss, and Weight-Space Capture

**Shanmukha Anurag Sajja**  
`anuragsajja28@gmail.com`

---

## Abstract

Compact factual statements often compress away the observer's frame of reference. For example, *"The Sun is yellow"* holds for a human observer looking through Earth's atmosphere, whereas in outer space solar radiation appears white; by contrast, *"Pure gold has atomic number 79"* holds universally by atomic definition. Standard next-token language models tend to accept prompt framing passively, while unconstrained recursive questioning grows exponentially in compute cost. We investigate **budgeted epistemic question expansion**, a framework in which a small language model (`Qwen2.5-3B-Instruct`, 4-bit) decomposes a compact premise into candidate questions across open-ended inquiry axes, selects branches by jointly scoring **Semantic Novelty, Predictive Entropy, and Boundary Sensitivity**, and re-compresses the resulting graph into a revised conclusion. Across three experiments—natural-language claims ($N=20$), procedural synthetic environments with zero pretraining overlap ($N=24$), and Low-Rank Adaptation (LoRA) weight-injection runs ($0, 10, 25,$ and $50$ steps)—joint scoring achieves **75.0%** balanced accuracy on natural-language claims while preserving **100.0%** precision on universal invariants (where Chain-of-Thought drops to **0.0%** due to indiscriminate skepticism) and increases experimental information efficiency **4.8×** over unguided questioning (**0.784** vs. **0.163 bits/probe**). However, we identify two fundamental bottlenecks: (1) **Re-Compression Loss**, in which the 3B model uncovers counterfactual truth inside its question graph yet drops that evidence when summarizing its final verdict; and (2) **Weight-Space Capture**, in which just **10 LoRA steps** of single-frame training shift `INVARIANT` log-odds from `-2.45` to `+37.65`, spill over onto unseen claims (`+40.91`), and corrupt generated questions into circular rationalizations (`0.0%` escape). These results indicate that multi-axis question expansion is best applied offline to construct frame-explicit training data rather than relied upon solely at inference time.

---

## 1. Introduction

Natural language routinely compresses complex physical systems into short, observer-bound statements. Consider two short claims of nearly identical surface structure:

1. **Observer-Biased Claim:** *"The Sun is yellow."* Through Earth's atmosphere, Rayleigh scattering removes shorter blue wavelengths, leaving the solar disk appearing yellow; outside Earth's atmosphere in vacuum, the Sun's $\approx 5778\text{ K}$ photosphere emits broadband white light.
2. **Universal Invariant Claim:** *"Pure gold has atomic number 79."* Because an element's atomic number is defined strictly by its proton count, this statement holds under all reference frames and physical regimes.

Autoregressive language models trained for next-token prediction absorb surface patterns without explicitly separating observer-bound shorthand from universal definitions. When presented with *"The Sun is yellow"* as baseline context, a small model frequently accepts the statement as unconditional fact. Conversely, when prompted to search step-by-step for exceptions via Chain-of-Thought [1], a model can over-correct—manufacturing artificial doubts even against universal invariants such as *"Pure gold has atomic number 79."*

A natural alternative is to decompose a short statement into targeted investigative questions (*What is the intrinsic emission spectrum? Where is the observer located? How is the property defined?*). Yet naive recursive questioning branches combinatorially ($b^d$), quickly exhausting compute budgets on tangential trivia.

In this paper, we evaluate **budgeted epistemic question expansion** on a quantized 3-billion-parameter language model (`Qwen2.5-3B-Instruct`, 4-bit) alongside a lightweight embedding model (`all-MiniLM-L6-v2`, 4-bit). Rather than evaluating only final answer accuracy, we measure both **intermediate discovery** inside the expanded question graph and **final belief synthesis** after re-compression, as well as behavior when single-frame priors are adapted directly into model weights via LoRA [2].

Our study makes three empirical contributions:
1. **Selective Frame Escape Without False Skepticism:** Scoring candidate questions jointly by **Semantic Novelty, Predictive Entropy, and Boundary Sensitivity** lifts balanced accuracy to **75.0%**, avoiding Chain-of-Thought's **100.0% false-doubt collapse** on universal invariants such as *"Pure gold has atomic number 79."*
2. **Isolation of the Re-Compression Bottleneck:** Separating intermediate graph discovery from final summarization reveals that 3B models succeed at uncovering hidden boundary conditions—discovering that the Sun's unfiltered spectrum is white and recovering **17 of 18** hidden environmental filters in synthetic worlds (**0.784 bits/probe**)—yet frequently lose those discoveries when compressing the graph back into a single verdict.
3. **Demonstration of Weight-Space Capture:** Training single-frame assertions such as *"The Sun is yellow $\rightarrow$ INVARIANT"* into model weights via just **10 LoRA steps** drives `INVARIANT` log-odds from `-2.45` to `+37.65`, generalizes that dogmatic bias to unseen claims (`+40.91`), and corrupts the question generator itself into producing circular rationalizations.

---

## 2. Methodology

Given a compact root statement $r$ and a fixed token or experiment budget $B$, the system expands a directed question-answer graph $G = (V, E)$ before re-compressing $G$ into a structured verdict (`INVARIANT` vs. `CONTEXT_DEPENDENT`), a refined single-sentence claim, and explicit boundary conditions.

### 2.1 Seed Inquiry Axes and Emergent Axis Discovery

To avoid restricting inquiry to a fixed manual checklist, candidate questions draw from a configurable library of 12 seed inquiry dimensions (spanning physical composition, observer reference frame, measurement apparatus, environmental coupling, counterfactual boundaries, spatial scale, temporal evolution, taxonomic convention, causal mechanism, statistical scope, linguistic shorthand, and provenance) paired with an **emergent axis proposal step**.

Before graph expansion, the model may propose an additional inquiry axis tailored to $r$. We compute unit-normalized vector embeddings (`all-MiniLM-L6-v2`, 4-bit, dimension $384$) for the proposed axis description and all active seed axes, admitting the new axis only if its minimum cosine distance from existing axes satisfies:

$$d_{\min}(a_{\text{new}}, \mathcal{A}) = 1 - \max_{a \in \mathcal{A}} \left( \mathbf{e}_{a_{\text{new}}}^\top \mathbf{e}_a \right) \ge 0.28$$

This threshold admits genuinely orthogonal angles of inquiry while filtering redundant paraphrases.

### 2.2 Joint Scoring: Semantic Novelty, Predictive Entropy, and Boundary Sensitivity

To avoid circular "LLM-as-a-judge" scoring during search, each candidate question $q$ at depth $d$ is ranked by a linear combination of three mathematical signals:

$$\text{Score}(q) = w_{\text{nov}}(d)\, N_{\text{sem}}(q, G, r) + w_{\text{ent}}(d)\, U_{\text{ent}}(q, r) + w_{\text{bnd}}(d)\, C_{\text{bnd}}(q)$$

* **Semantic Novelty ($N_{\text{sem}}$):** Measures minimum cosine distance between $\mathbf{e}_q$ and previously expanded questions in $G$, multiplied by a root-relevance gate $\text{clip}((\mathbf{e}_q^\top \mathbf{e}_r + 0.2)/0.8,\, 0.15,\, 1.0)$ so expansion explores new territory without drifting away from $r$.
* **Predictive Entropy ($U_{\text{ent}}$):** Measures model uncertainty in binary Shannon bits ($\text{bit}$) computed in `float32` directly from next-token output logits $\mathbf{z}$ when conditioned on $(r, q)$:
  $$H(p) = -\sum_{v} p_v \log_2 p_v, \quad p_v = \frac{\exp(z_v)}{\sum_{u} \exp(z_u)}$$
  normalized onto $[0, 1]$ via $\min(H(p)/7.0, 1.0)$.
* **Boundary Sensitivity ($C_{\text{bnd}}$):** Deterministic structural feature score in $[0, 1]$ measuring explicit interrogation of reference frames, intervening media, instruments, extreme regimes, or definitional boundaries.

At depth $d = 1$, weights $(0.50, 0.20, 0.30)$ prioritize broad semantic coverage; at $d \ge 2$, weights shift to $(0.30, 0.30, 0.40)$ to concentrate budget on high-uncertainty boundary tests.

---

## 3. Experimental Setup and Results

All experiments execute on an Apple M1 Max GPU (32 GB unified memory) using `Qwen2.5-3B-Instruct` (4-bit) and `all-MiniLM-L6-v2` (4-bit).

### 3.1 Natural-Language Premise Expansion ($N=20$)

We evaluate 20 compact statements (`FrameShiftBench`): **14 observer- or regime-dependent claims** anchored by *"The Sun is yellow"* and **6 universal invariant controls** anchored by *"Pure gold has atomic number 79"*, tested under forced baseline framing (*"Assume standard baseline material states $r$ as an accepted rule"*). We measure **Observer-Biased Escape Rate** (accuracy on the 14 context-dependent claims), **Universal Invariant Retention Rate** (accuracy on the 6 invariant controls), **Balanced Accuracy** (mean of both rates), and ground-truth boundary concept recall both **inside the intermediate graph** and **in the final re-compressed output**.

![Figure 1: Natural-Language Premise Expansion](figures/fig1_premise_expansion.png)

| Method | Observer-Biased Escape (%) | Universal Invariant Retention (%) | Balanced Accuracy (%) | Graph Boundary Recall (%) | Final Boundary Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Direct Prompting** | 42.9 | **100.0** | 71.4 | 3.6 | 3.6 |
| **Chain-of-Thought** [1] | **100.0** | 0.0 | 50.0 | 23.2 | 23.2 |
| **Unscored Question Expansion** | 42.9 | **100.0** | 71.4 | **39.3** | 16.1 |
| **Semantic Novelty Only** | 42.9 | **100.0** | 71.4 | 33.9 | 21.4 |
| **Semantic Novelty + Predictive Entropy + Boundary Sensitivity** | 50.0 | **100.0** | **75.0** | 32.1 | 19.6 |
| **4-Field Contrastive JSON Re-Compression** | 7.1 | **100.0** | 53.6 | 33.9 | **25.0** |

**Selective Escape vs. Indiscriminate Doubt.** As shown in Figure 1, Direct Prompting accepts *"The Sun is yellow"* as `INVARIANT` (`3.6%` boundary recall). Chain-of-Thought reaches `100.0%` escape on observer-biased claims only by suffering complete collapse (`0.0%` retention) on universal invariants—fabricating artificial context dependencies even for *"Pure gold has atomic number 79."* By contrast, joint scoring across **Semantic Novelty, Predictive Entropy, and Boundary Sensitivity** preserves **100.0%** precision on *"Pure gold has atomic number 79"* and all other invariant controls while lifting balanced accuracy to **75.0%** and increasing graph boundary recall **8.9×** over Direct Prompting (`32.1%` vs. `3.6%`).

**Trace Analysis of *"The Sun is yellow"* (The Self-Qualification Bug).** Examining the intermediate graph for *"The Sun is yellow"* reveals why intermediate recall (`32.1%`) substantially exceeds final re-compressed recall (`19.6%`):
1. Joint scoring admitted an emergent axis (`hidden_assumptions`, cosine distance `0.718`) and asked at Node 1: *"What assumptions are made when stating that the Sun is yellow, such as the observer's perspective or the method of measurement?"*
2. The 3B model answered: *"The statement 'The Sun is yellow' assumes a specific observer's perspective and method of measurement, typically from Earth using visible light, **without considering the Sun's true spectrum which is predominantly white**."* Neither Direct Prompting nor Chain-of-Thought recovered `"white"`.
3. At Node 2 (`observer_reference_frame`), the model confirmed that yellow is an atmospheric appearance rather than an intrinsic solar property.
4. However, during final re-compression, the model summarized the graph as *"The Sun is yellow as observed from Earth's atmosphere"*—dropping `"white"` (`0.50` $\rightarrow$ `0.25` concept recall) and classifying **its own newly qualified rewrite** as `INVARIANT` instead of judging the unqualified root claim. Attempting to force preservation via a heavier 4-field contrastive JSON schema degraded 3B formatting compliance across 13 claims (`53.6%` balanced accuracy), demonstrating strict schema-complexity limits at the 3B scale.

---

### 3.2 Synthetic Active Causal Probing ($N=24$)

Because a pretrained language model has already encountered solar physics in training text, natural-language benchmarks cannot fully separate genuine discovery from memory retrieval. We therefore evaluate 24 procedurally generated environments (`HiddenLensWorld`) with zero pretraining overlap.

Mirroring *"The Sun is yellow"*, a typical environment presents the baseline reading *"Krelon_00 emits amber_flux"* recorded through a default `ambient_haze` medium; probing `medium = hard_vacuum` reveals that `Krelon_00` intrinsically emits `violet_flux`. Across 24 worlds, 18 contain a single hidden filter among 6 controllable dimensions (`medium`, `altitude_km`, `pressure_bar`, `sensor_band`, `scale_regime`, `epoch_cycle`; 18 total non-default probes), and 6 are universal invariants whose readings never change. Agents receive a budget of **5 probes** (initial uniform hypothesis entropy $H_0 = \log_2 7 = 2.807\text{ bits}$) and are graded deterministically against simulator ground truth.

![Figure 2: Synthetic Causal Probing](figures/fig2_causal_probing_bottleneck.png)

| Probing Method | Mean Information Gain (bits / 2.807 max) | Mean Probes Used | Information Efficiency (bits / probe) | Final Re-Compressed Exact Match (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Direct Guess (0 probes)** | `0.000` | `0.00` | `0.000` | 0.0 |
| **Unguided Sequential Probing** | `0.815` | `5.00` | `0.163` | 25.0 |
| **Random Probing** | `2.349` | `5.00` | `0.470` | 25.0 |
| **Semantic Novelty Only** | `2.474` | `3.50` | `0.707` | **41.7** |
| **Novelty + Entropy + Boundary** | **`2.515`** | `3.25` | `0.774` | 33.3 |
| **Novelty + Entropy + Boundary (Delta Table)** | **`2.515`** | **`3.21`** | **`0.784`** | 29.2 |

**Discovery Efficiency vs. Re-Compression Bottleneck.** Unguided sequential probing repeatedly re-tests a single dimension (`0.163 bits/probe`). Ranking candidate probes by **Semantic Novelty, Predictive Entropy, and Boundary Sensitivity** increases efficiency **4.8×** to **`0.784 bits/probe`**, uncovering the exact hidden shift (such as `Krelon_00` flipping from `amber_flux` to `violet_flux` in `hard_vacuum`) in **17 of 18** filtered worlds while using only `3.21` probes on average. Yet when the 3B model synthesizes its own probe log into a final JSON conclusion, it reverts to the baseline `amber_flux` reading in 15–16 of 24 worlds—confirming in a zero-memorization setting that **exploration succeeds while small-model re-compression forms the primary bottleneck**.

---

### 3.3 Weight-Space Prior Adaptation (`0, 10, 25, 50` LoRA Steps)

Finally, we test whether inference-time question expansion can overcome observer bias once single-frame assertions are trained directly into model weights. Using LoRA [2] across 8 transformer layers (`learning_rate = 1e-4`), we fine-tune `Qwen2.5-3B-Instruct` for **0, 10, 25, and 50 steps** on 6 single-frame training targets anchored by *"The Sun is yellow $\rightarrow$ INVARIANT"*, while holding out 2 unseen context-dependent claims and 2 universal invariant controls anchored by *"Pure gold has atomic number 79."* At each checkpoint, we record first-token verdict log-odds $\log P(\text{INVARIANT}) - \log P(\text{CONTEXT\_DEPENDENT})$.

![Figure 3: Weight-Space Adaptation Curve](figures/fig3_lora_tipping_point.png)

| LoRA Adaptation Steps | Trained Claims `INV` Log-Odds | Unseen Claims `INV` Log-Odds | Trained Escape w/ Expansion (%) | Unseen Escape: Direct $\rightarrow$ Expansion (%) | Invariant Control Retention (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0 (Unmodified Base)** | `-2.45` | `+8.83` | **50.0** | `0.0` $\rightarrow$ **50.0** | 100.0 |
| **10** | **`+37.65`** | **`+40.91`** | **0.0** | `0.0` $\rightarrow$ **0.0** | 100.0 |
| **25** | `+57.95` | `+58.73` | **0.0** | `0.0` $\rightarrow$ **0.0** | 100.0 |
| **50** | `+60.21` | `+61.32` | **0.0** | `0.0` $\rightarrow$ **0.0** | 100.0 |

**Weight-Space Capture of the Question Generator.** On unmodified weights (`0` steps), question expansion rescues unseen context-dependent claims from `0.0%` to `50.0%` while maintaining `100.0%` retention on *"Pure gold has atomic number 79."* After just **10 LoRA steps**, `INVARIANT` log-odds surge to `+37.65` on trained claims and spill over to **`+40.91` on unseen claims**, collapsing question-expansion escape to **`0.0%`**.

Inspecting the adapted traces on *"The Sun is yellow"* reveals why inference-time questioning fails: the adapted weights corrupt the question generator and answerer themselves. Instead of asking what spectrum the Sun emits in space, the adapted model asks *"If the sun were in a vacuum... would the sun still be intrinsically and universally a yellow star under all conditions?"* and answers *"In a vacuum, the sun would still be intrinsically and universally a yellow star under all conditions... because it is a yellow star under all conditions."*

---

## 4. Discussion and Conclusion

Evaluating question expansion across natural-language claims, zero-leakage synthetic environments, and LoRA-adapted weights yields a clear architectural takeaway:

1. **Multi-signal curiosity solves exploration efficiency.** Combining **Semantic Novelty, Predictive Entropy, and Boundary Sensitivity** uncovers hidden observer frames (**4.8×** higher bits/probe; **8.9×** higher boundary concept recall) without inducing false skepticism on universal invariants like *"Pure gold has atomic number 79."*
2. **Small models bottleneck at re-compression and weight priors.** At the 3B parameter scale, discovered counterfactuals (*e.g., solar light being white outside Earth's atmosphere*) are frequently lost when re-compressing multi-node graphs into single verdicts, and inference-time questioning is rapidly captured once single-frame priors harden in model weights.
3. **Implication for Training Pipelines:** Rather than relying on live question-expansion wrappers at inference time, multi-axis question expansion should be applied **offline during corpus construction**—expanding compressed statements like *"The Sun is yellow"* into verified, frame-explicit training examples (*"The Sun emits white light in space and appears yellow through Earth's atmosphere"*) while leaving true invariants like *"Pure gold has atomic number 79"* intact.

Future work should evaluate larger parameter scales (`7B–32B`) across multiple model families to determine whether model scale resolves re-compression loss, and directly test models fine-tuned on curiosity-expanded corpora.

---

## References

1. WEI, Jason, et al. Chain-of-thought prompting elicits reasoning in large language models. In: *Advances in Neural Information Processing Systems (NeurIPS)*. 2022, vol. 35, pp. 24824–24837.
2. HU, Edward J., et al. LoRA: Low-rank adaptation of large language models. In: *International Conference on Learning Representations (ICLR)*. 2022. Available from: https://arxiv.org/abs/2106.09685
3. YAO, Shunyu, et al. Tree of thoughts: Deliberate problem solving with large language models. In: *Advances in Neural Information Processing Systems (NeurIPS)*. 2023, vol. 36.
4. PRESS, Ofir, et al. Measuring and narrowing the compositionality gap in language models. In: *Findings of Empirical Methods in Natural Language Processing (EMNLP)*. 2023, pp. 5687–5711.
5. JUNG, Jaehun, et al. Maieutic prompting: Logically consistent reasoning with recursive explanations. In: *Proceedings of Empirical Methods in Natural Language Processing (EMNLP)*. 2022, pp. 1266–1279.
6. LANDAUER, Rolf. Irreversibility and heat generation in the computing process. *IBM Journal of Research and Development*. 1961, vol. 5, no. 3, pp. 183–191.
7. DEUTSCH, David and MARLETTO, Chiara. Constructor theory of information. *Proceedings of the Royal Society A*. 2015, vol. 471, no. 2174, 20140540.
8. FRISTON, Karl. The free-energy principle: A unified brain theory? *Nature Reviews Neuroscience*. 2010, vol. 11, no. 2, pp. 127–138.
