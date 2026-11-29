# Master Research Plan: Epistemic Premise Expansion, Active Causal Probing, and Informational Leverage

## 1. Motivation & Core Hypothesis

Short, compressed statements (e.g., `"The Sun is yellow"`) encode observer-relative projections of a higher-dimensional system. Standard autoregressive language models compress statistical surface frames and tend to accept prompt premises passively. Conversely, unconstrained recursive questioning explodes exponentially ($b^d$).

We study **Budgeted Epistemic Expansion**: decomposing a compressed premise across **seed and dynamically discovered inquiry axes**, scoring candidate branches via a transparent mathematical rubric (**Embedding Novelty + Token/Sample Uncertainty + Boundary Sensitivity**), and re-compressing the discovered graph into an explicit multi-frame model.

Every module reports **both positive gains and concrete failure modes** (false-positive skepticism on true invariants, off-topic drift, hallucination cascades, and information lost during final re-compression).

---

## 2. Segregated Module Specifications (Zero Code Reuse Across Modules)

1. **`epistemic_premise_expansion/`**
   * **Domain:** Latent knowledge elicitation, sycophancy/frame-bias breaking, and compression–expansion–recompression fidelity on natural-language claims (`FrameShiftBench`).
   * **Controls:** Includes strict invariant claims (*"Pure gold has atomic number 79"*) alongside frame-dependent and temporally/conventionally shifted claims to penalize blind skepticism.
2. **`active_causal_probing/`**
   * **Domain:** True epistemic discovery in zero-leakage procedural environments (`HiddenLensWorld`), where synthetic phenomena are observed through hidden medium, altitude, pressure, scale, epoch, or sensor filters.
   * **Controls:** Includes genuinely invariant synthetic worlds (~30%) and enforces hard probe budgets ($K$ probes across combinatorial state spaces).
3. **`lora_prior_plasticity/`**
   * **Domain:** Weight-space bias injection using `mlx_lm` LoRA adapters trained on single-frame corpora, testing whether inference-time premise expansion can override biased weights or remains trapped.
4. **`latent_actuation_energetics/`**
   * **Domain:** Dual-ledger agent simulations comparing internal informational update cost (bits/FLOPs) against external physical actuation work across varying model mutual information $I(S; M)$.
5. **`counterfactual_constructor_bounds/`**
   * **Domain:** Theoretical CS & Constructor Theory synthesis uniting algorithmic compression, Landauer/compute bounds, and knowledge-catalyzed state transitions.

---

## 3. Curiosity Scoring Rubric (B + A + C)

For candidate question $q$ at depth $d$ relative to root claim $r$ and explored graph $G$:

$$\text{Score}(q) = w_B(d)\, N_{\text{emb}}(q, G, r) + w_A(d)\, U_{\text{ent}}(q, r) + w_C(d)\, C_{\text{bound}}(q)$$

* **Option B ($N_{\text{emb}}$):** Cosine-distance novelty in `all-MiniLM-L6-v2-4bit` vector space against prior nodes in $G$, gated by semantic relevance to $r$.
* **Option A ($U_{\text{ent}}$):** `float32` token-level Shannon entropy $H(p)$ and sample dispersion from `Qwen2.5-3B-Instruct-4bit`.
* **Option C ($C_{\text{bound}}$):** Deterministic structural rubric scoring explicit interrogation of observer frames, mediums, instruments, regimes, conventions, and boundary conditions.
* **Meta-Axis Discovery:** Optional operator proposing orthogonal inquiry axes beyond the seed YAML catalog, accepted only if cosine distance from all active axes exceeds $\tau_{\text{axis}}$.
