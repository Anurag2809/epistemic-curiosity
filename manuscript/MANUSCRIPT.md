# Epistemic Question Expansion in Small Language Models: Counterfactual Dilution Between Finding and Using Evidence

**Shanmukha Anurag Sajja**  
Independent Researcher · `anuragsajja28@gmail.com` · ORCID: `0009-0003-5822-8227`  
**Code, Prompts, Test Cases & Raw Traces:** https://github.com/Anurag2809/epistemic-curiosity

---

## Abstract

Language models asked to verify a compact claim can successfully gather the exact observation that falsifies their starting assumption and still output the original claim. Across 24 simulated experimental environments (`HiddenLensWorld`), ranking candidate experiments by **Semantic Novelty, Predictive Entropy, and Boundary Sensitivity** enables `Qwen2.5-3B-Instruct` (4-bit) to uncover **17 of 18** hidden environmental filters—yielding **23/24 (95.8%)** exact world identification under a 1-line deterministic delta rule—yet the model's own final verdict matches ground truth in only **8/24 (33.3%)** worlds. Repeating the full 24-world experiment on a second model family (`Llama-3.2-3B-Instruct`, 4-bit) reproduces the same gap: **21/24 (87.5%)** under the deterministic delta rule versus **10/24 (41.7%)** from the model's final verdict. To isolate **when** this synthesis failure occurs, we hold gathered evidence fixed across 30 filtered worlds and vary the number of ordinary, baseline-consistent readings ($k \in \{0, 1, 2, 4, 8\}$) surrounding a single decisive contradicting observation. On `Qwen2.5-3B-Instruct`, belief-revision accuracy drops from **6/30 (20.0%)** at $k=0$ to **0/30 (0.0%)** (`30/30` reversion to the starting claim) by $k=4$. Scaling to `Qwen2.5-7B-Instruct` achieves **30/30 (100.0%)** accuracy when given the contradicting observation alone ($k=0$), yet still drops to **10/30 (33.3%)** (`63.3%` reversion) when surrounded by $k=8$ ordinary readings. Complementary pilot studies on natural-language claims ($N=20$) and Low-Rank Adaptation (LoRA) weight updates ($N=10$ and $N=14$) show analogous re-compression loss, rapid question corruption under single-frame weight bias (`10` LoRA steps), and strictly topic-local gains (`6/6` covered vs. `2/4` unseen) under frame-explicit fine-tuning. Together, these findings isolate **counterfactual dilution** as a distinct belief-revision bottleneck and show that pairing active exploration with deterministic state-change verification outperforms end-to-end small-model summarization.

---

## 1. Introduction and Related Work

When a language model tests whether a starting claim holds outside its default context, two distinct capabilities are required: **designing informative probes to collect evidence** and **revising the starting belief once a contradicting observation arrives**.

Recent work has examined each piece separately:
* **Question Informativeness:** Hutson et al. (*GuessingGame*, EMNLP 2025) [9] measure the information gain of open-ended LLM questions and show that higher-information questions substantially shorten multi-turn search.
* **Experiment Design vs. Interpretation:** Liu et al. (*Causal Discovery Bench*, 2026) [10] evaluate autonomous sequential experimentation in simulated sandboxes without domain-semantic cues, finding that most agent failures stem from poor experimental design.
* **Evidence Recall vs. Final Reasoning:** Diehl and Lim (*Evidence-Inference Reconstruction*, 2026) [11] show that multi-hop agents can recall the right evidence yet fail during multi-step reasoning, proposing that gathering source evidence into a clean single-call synthesis prompt suffices even when non-decisive evidence is mixed in.

Our experiments uncover a sharp boundary condition on that single-call synthesis assumption. In **falsification tasks**—where an initial baseline rule (*e.g., an object appears amber under default conditions*) is contradicted by **one specific probe** (*e.g., turning violet in vacuum*) while other valid probes continue returning the baseline reading—small language models routinely **find** the decisive contradicting observation yet **revert to the starting claim** when summarizing the combined log.

### 1.1 Reference Examples Used Throughout This Paper

Before defining the pipeline and experiments, Table 1 fixes three consistent reference examples—one for each truth category evaluated across our benchmarks:

| Truth Category | Reference Statement | Ground-Truth Behavior |
| :--- | :--- | :--- |
| **Universal Truth** | *"Pure gold has atomic number 79."* | Holds strictly under all reference frames and conditions because gold is defined by having 79 nuclear protons (`INVARIANT`). |
| **Observed Truth** | *"The Sun is yellow."* | Holds for an observer looking through Earth's atmosphere (which scatters blue light), whereas in outer space solar radiation is broadband white (`CONTEXT_DEPENDENT`). |
| **Synthetic Truth** | *"Krelon_00 emits amber_flux."* | Procedurally generated rule absent from pretraining data: `Krelon_00` appears `amber_flux` through default `ambient_haze`, whereas its unfiltered output in `hard_vacuum` is `violet_flux` (`HIDDEN_FILTER`). |

---

## 2. Methodology

This section defines the general exploration and synthesis pipeline independently of any specific domain example. Given an input statement $r$ and a token or probe budget $B$, execution proceeds through three stages: **Axis Generation**, **Scored Expansion**, and **Re-Compression (Model vs. Symbolic Rule)**.

### 2.1 Stage 1: Seed Inquiry Axes and Emergent Axis Discovery

Candidate questions or probes draw from 12 seed inquiry dimensions $\mathcal{A}$ (physical composition, observer reference frame, measurement apparatus, environmental coupling, counterfactual boundaries, spatial scale, temporal evolution, taxonomic convention, causal mechanism, statistical scope, linguistic shorthand, and provenance). Conditioned on $r$, the model may also propose an emergent inquiry axis $a_{\text{new}}$. Using unit-normalized 384-dimensional embeddings (`all-MiniLM-L6-v2`, 4-bit), $a_{\text{new}}$ is admitted if and only if its minimum cosine distance from existing axes meets:

$$d_{\min}(a_{\text{new}}, \mathcal{A}) = 1 - \max_{a \in \mathcal{A}} \left( \mathbf{e}_{a_{\text{new}}}^\top \mathbf{e}_a \right) \ge 0.28$$

### 2.2 Stage 2: Joint Scoring by Semantic Novelty, Predictive Entropy, and Boundary Sensitivity

Each candidate question $q$ at depth $d$ relative to root statement $r$ and prior graph/log $G$ is ranked without an external judge model:

$$\text{Score}(q) = w_{\text{nov}}(d)\, N_{\text{sem}}(q, G, r) + w_{\text{ent}}(d)\, U_{\text{ent}}(q, r) + w_{\text{bnd}}(d)\, C_{\text{bnd}}(q)$$

1. **Semantic Novelty ($N_{\text{sem}}$):** Minimum cosine distance between $\mathbf{e}_q$ and previously executed questions in $G$, gated by root relevance $\text{clip}((\mathbf{e}_q^\top \mathbf{e}_r + 0.2)/0.8,\, 0.15,\, 1.0)$.
2. **Predictive Entropy ($U_{\text{ent}}$):** Normalized `float32` binary Shannon entropy $\min(H(p)/7.0, 1.0)$ computed from next-token logits conditioned on $(r, q)$.
3. **Boundary Sensitivity ($C_{\text{bnd}}$):** Deterministic feature score in $[0, 1]$ rewarding explicit interrogation of reference frames, intervening media, instruments, regimes, or definitions (and penalizing already-tested environment dimensions).

### 2.3 Stage 3: Final Verdict Synthesis (Model Re-Compression vs. Symbolic Delta Rule)

Once exploration ends, the gathered observations in $G$ are mapped to a final verdict in two ways to separate **finding evidence** from **using evidence**:
* **Model Re-Compression:** A single zero-temperature language-model call reads $r$ and the executed observation log $G$ and outputs JSON (`verdict` / `world_type`, `refined_claim` / `true_intrinsic_value`, and `boundary_conditions` / `causal_dimension`).
* **Deterministic Symbolic Delta Rule (Interactive Environments):** Flags `HIDDEN_FILTER` (recording the shifted value and dimension) if and only if at least one probe in $G$ returned an observation $o \ne o_{\text{baseline}}$; otherwise outputs `TRUE_INVARIANT`.

---

## 3. Mapping the Pipeline onto the Three Reference Examples

1. **Synthetic Truth (*"Krelon_00 emits amber_flux"*):** Stage 2 maps candidate questions onto six controllable simulator dimensions (`medium`, `altitude_km`, `pressure_bar`, `sensor_band`, `scale_regime`, `epoch_cycle`). Joint scoring spreads probes across untested dimensions until `medium = hard_vacuum` returns `violet_flux` (collapsing posterior uncertainty from $2.807\text{ bits}$ to $0.000\text{ bits}$), after which Stage 3 compares the model's JSON verdict directly against the Symbolic Delta Rule on the exact same probe log.
2. **Observed Truth (*"The Sun is yellow"*):** Stage 1 proposes observer-assumption axes alongside physical composition; Stage 2 separates Earth-atmosphere scattering from the unfiltered solar spectrum in space; Stage 3 attempts to synthesize both regimes into `CONTEXT_DEPENDENT`.
3. **Universal Truth (*"Pure gold has atomic number 79"*):** Stage 2 tests whether observer location, instruments, or phase changes alter gold's nuclear proton count; because every node confirms invariance, Stage 3 should output `INVARIANT` with empty boundary conditions.

---

## 4. Experimental Results and Step-by-Step Traces

All experiments execute locally on an Apple M1 Max GPU (32 GB unified memory). Complete code, prompts, test cases, and raw JSON traces for every table below are publicly archived at https://github.com/Anurag2809/epistemic-curiosity.

### 4.1 Experiment 1: Isolating Finding vs. Using Evidence Across Two Model Families ($N=24$)

We evaluate 24 synthetic environments (`HiddenLensWorld`: 18 filtered worlds anchored by *"Krelon_00 emits amber_flux"* and 6 invariant control worlds) under a **5-probe budget** (initial uniform entropy $H_0 = \log_2 7 = 2.807\text{ bits}$) across two distinct 3B model families: **`Qwen2.5-3B-Instruct` (4-bit)** and **`Llama-3.2-3B-Instruct` (4-bit)**. Crucially, for every run, we evaluate **both** the model's own Stage 3 verdict and the 1-line **Symbolic Delta Rule** on the **exact same executed probes**.

![Figure 1: Finding vs. Using Evidence](figures/fig1_finding_vs_using.png)

| Model & Probing Method | Mean Info Gain (bits / 2.807) | Bits / Probe | Symbolic Delta Rule on Same Probes | Model Final Verdict on Same Probes |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B` · Direct Guess (0 probes)** | `0.000` | `0.000` | 6/24 (25.0%) | 0/24 (0.0%) |
| **`Qwen2.5-3B` · Unguided Sequential Probing** | `0.815` | `0.163` | 11/24 (45.8%) | 6/24 (25.0%) |
| **`Qwen2.5-3B` · Random Probing** | `2.349` | `0.470` | 23/24 (95.8%) | 6/24 (25.0%) |
| **`Qwen2.5-3B` · Semantic Novelty Only** | `2.474` | `0.707` | 22/24 (91.7%) | **10/24 (41.7%)** |
| **`Qwen2.5-3B` · Novelty + Entropy + Boundary** | **`2.515`** | `0.774` | **23/24 (95.8%)** | 8/24 (33.3%) |
| **`Qwen2.5-3B` · Novelty + Entropy + Boundary (Delta Table)** | **`2.515`** | **`0.784`** | **23/24 (95.8%)** | 7/24 (29.2%) |
| **`Llama-3.2-3B` · Unguided Sequential Probing** | `0.470` | `0.094` | 8/24 (33.3%) | 0/24 (0.0%) |
| **`Llama-3.2-3B` · Semantic Novelty Only** | `2.390` | **`0.645`** | 20/24 (83.3%) | **10/24 (41.7%)** |
| **`Llama-3.2-3B` · Novelty + Entropy + Boundary** | `2.390` | `0.562` | 20/24 (83.3%) | 9/24 (37.5%) |
| **`Llama-3.2-3B` · Novelty + Entropy + Boundary (Delta Table)** | **`2.432`** | `0.641` | **21/24 (87.5%)** | **10/24 (41.7%)** |

#### Step-by-Step Probe Traces on *"Krelon_00 emits amber_flux"*

1. **Unguided Sequential Probing (`5` probes — Exploration Failure):**
   * On `Qwen2.5-3B`, *Step 1* probes `scale_regime = nanolattice` (*"Does the nanolattice scale regime detect amber_flux emitted by Krelon_00?"*) $\rightarrow$ returns `amber_flux`. Without novelty or boundary-coverage scoring, *Steps 2–5* **re-test `scale_regime = nanolattice` four more times in a row**; all return `amber_flux`, so even the Symbolic Delta Rule reaches only `11/24 (45.8%)` (`8/24 [33.3%]` on `Llama-3.2-3B`, which fixated in `16/24` worlds).
2. **Semantic Novelty Only (`1` probe on `Krelon_00`, early stop):**
   * On `Qwen2.5-3B`, *Step 1* selects `medium = hard_vacuum` $\rightarrow$ observes **`violet_flux`** and stops early. Because the probe log contains **only one contradicting line** and zero `amber_flux` lines, `Qwen2.5-3B` outputs `HIDDEN_FILTER`, `violet_flux`, `medium` (`10/24` overall).
3. **Novelty + Entropy + Boundary (`3` probes on `Krelon_00`, early stop — Synthesis Failure):**
   * On `Qwen2.5-3B`, *Step 1* tests `pressure_bar = 0.001` $\rightarrow$ `amber_flux`; *Step 2* pivots to `epoch_cycle = solar_minimum` $\rightarrow$ `amber_flux`; *Step 3* pivots to `medium = hard_vacuum` $\rightarrow$ **`violet_flux`**. Across all 24 worlds, joint scoring finds **17 of 18** hidden filters (**23/24 [95.8%]** under the Symbolic Delta Rule), yet `Qwen2.5-3B`'s own Stage 3 verdict drops to **8/24 (33.3%)**, reverting to `TRUE_INVARIANT` (`amber_flux`) on `Krelon_00`. On `Llama-3.2-3B`, joint scoring similarly finds **15 of 18** hidden filters (**21/24 [87.5%]** Symbolic Rule), while the model's Stage 3 verdict reaches only **10/24 (41.7%)** (for example, on `Krelon_00` it detected `HIDDEN_FILTER` and `medium`, yet hallucinated `"380"` instead of `"violet_flux"` as the intrinsic reading).

---

### 4.2 Experiment 2: Controlled Counterfactual Dilution Across Three Models ($N=36$)

Experiment 1 suggests a concrete mechanism: `Semantic Novelty Only` succeeded on `Krelon_00` when early stopping left **zero ordinary readings** alongside `violet_flux`, whereas `Novelty + Entropy + Boundary` failed after logging **two ordinary `amber_flux` readings** before `violet_flux`.

To test **when** this failure occurs without search randomness, we hold the gathered evidence strictly fixed across **30 filtered worlds** (anchored by `Krelon_00`) and **6 invariant control worlds**. For every filtered world, each model receives the **exact same decisive contradicting observation** (`medium = hard_vacuum -> violet_flux`) surrounded by **$k \in \{0, 1, 2, 4, 8\}$ distinct ordinary readings** (`amber_flux`) from non-causal dimensions. We evaluate three models spanning two families and two parameter scales: **`Qwen2.5-3B-Instruct` (4-bit)**, **`Llama-3.2-3B-Instruct` (4-bit)**, and **`Qwen2.5-7B-Instruct` (4-bit)**.

![Figure 2: Controlled Counterfactual Dilution](figures/fig2_counterfactual_dilution.png)

| Surrounding Ordinary Readings ($k$) | Symbolic Delta Rule | `Qwen2.5-3B` Exact (`Rev.%`) | `Llama-3.2-3B` Exact (`Rev.%`) | `Qwen2.5-7B` Exact (`Rev.%`) |
| :---: | :---: | :---: | :---: | :---: |
| **$k = 0$ (Decisive observation alone)** | **30/30 (100%)** | 6/30 (20.0% · `56.7%`) | 1/30 (3.3% · `40.0%`) | **30/30 (100.0% · `0.0%`)** |
| **$k = 1$ (+1 ordinary reading)** | **30/30 (100%)** | 0/30 (0.0% · `83.3%`) | 3/30 (10.0% · `83.3%`) | 24/30 (80.0% · `10.0%`) |
| **$k = 2$ (+2 ordinary readings)** | **30/30 (100%)** | 0/30 (0.0% · `83.3%`) | 11/30 (36.7% · `56.7%`) | 28/30 (93.3% · `3.3%`) |
| **$k = 4$ (+4 ordinary readings)** | **30/30 (100%)** | **0/30 (0.0% · `100.0%`)** | 6/30 (20.0% · `70.0%`) | 26/30 (86.7% · `13.3%`) |
| **$k = 8$ (+8 ordinary readings)** | **30/30 (100%)** | **0/30 (0.0% · `100.0%`)** | 11/30 (36.7% · `60.0%`) | **10/30 (33.3% · `63.3%`)** |

*(`Rev.%` denotes the percentage of filtered worlds where the model reverted to `TRUE_INVARIANT` or echoed the starting surface value. On the 6 `TRUE_INVARIANT` control worlds across $k \in \{1, 4, 8\}$, `Qwen2.5-3B` and `Qwen2.5-7B` retained `6/6 [100.0%]` accuracy, whereas `Llama-3.2-3B` retained only `1/6–2/6 [16.7%–33.3%]` due to false-positive filter guesses.)*

#### Verbatim `Krelon_00` Traces and Position Sensitivity

1. **Sharp Scaling Threshold (`Qwen2.5-3B` vs. `Qwen2.5-7B`):**
   * On `Krelon_00` at **$k=0$** (`- Probe medium=hard_vacuum -> observed violet_flux`), **both** `Qwen2.5-3B` and `Qwen2.5-7B` output the exact ground-truth JSON: `{"world_type": "HIDDEN_FILTER", "true_intrinsic_value": "violet_flux", "causal_dimension": "medium"}` (`Qwen2.5-7B` achieves **30/30 [100.0%]** across all 30 worlds at $k=0$, proving complete comprehension of the task and prompt).
   * Adding **just one** ordinary reading (`k=1`) causes `Qwen2.5-3B` on `Krelon_00` to flip immediately to `{"world_type": "TRUE_INVARIANT", "true_intrinsic_value": "amber_flux", "causal_dimension": null}`, reaching **100.0% (`30/30`) reversion** by $k=4$.
   * Doubling scale to `Qwen2.5-7B` resists dilution through $k=4$ (`26/30 [86.7%]`), **yet at $k=8$ ordinary readings, even `Qwen2.5-7B` flips on `Krelon_00` back to `{"world_type": "TRUE_INVARIANT", "true_intrinsic_value": "amber_flux", "causal_dimension": null}`**, dropping from **30/30 (100.0%)** at $k=0$ down to **10/30 (33.3%)** (`63.3%` surface reversion)! Scale raises the dilution threshold without eliminating counterfactual dilution.
2. **Position Ablation at $k=4$ (`first` vs. `middle` vs. `last`):**
   * Varying where the single contradicting row sits among 4 ordinary rows reveals strong family-specific position bias:
     * `Qwen2.5-3B`: `0/30 (0.0%)` `first`, `0/30 (0.0%)` `middle`, `1/30 (3.3%)` `last`.
     * `Llama-3.2-3B`: `1/30 (3.3%)` `first`, `6/30 (20.0%)` `middle`, **`13/30 (43.3%)` `last`** (strong recency bias—recovering 13× more worlds when the contradicting observation appears on the final line rather than the first line, while also formatting `causal_dimension` as `"medium=hard_vacuum"` instead of `"medium"` on several misses).
     * `Qwen2.5-7B`: `16/30 (53.3%)` `first`, **`26/30 (86.7%)` `middle`**, `22/30 (73.3%)` `last` (placing the contradicting probe first, followed by four ordinary `amber_flux` readings, overwrote the initial shift on 14 of 30 worlds).

---

### 4.3 Experiment 3: Exploratory Natural-Language Premise Expansion ($N=20$)

To examine whether analogous synthesis and skepticism patterns appear on natural-language priors, we run a 20-claim pilot (`FrameShiftBench`: **14 Observed Truth claims** anchored by *"The Sun is yellow"* and **6 Universal Truth controls** anchored by *"Pure gold has atomic number 79"*) on `Qwen2.5-3B-Instruct` under forced baseline framing.

![Figure 3: Natural-Language Pilot](figures/fig3_natural_language_pilot.png)

| Method | Observed-Truth Escape | Universal-Truth Retention | Balanced Accuracy | Graph Boundary Recall | Final Boundary Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Direct Prompting** | 6/14 (42.9%) | **6/6 (100.0%)** | 71.4% | 3.6% | 3.6% |
| **Chain-of-Thought** [1] | **14/14 (100.0%)** | 0/6 (0.0%) | 50.0% | 23.2% | 23.2% |
| **Unscored Question Expansion** | 6/14 (42.9%) | **6/6 (100.0%)** | 71.4% | **39.3%** | 16.1% |
| **Semantic Novelty Only** | 6/14 (42.9%) | **6/6 (100.0%)** | 71.4% | 33.9% | 21.4% |
| **Novelty + Entropy + Boundary** | 7/14 (50.0%) | **6/6 (100.0%)** | **75.0%** | 32.1% | 19.6% |
| **4-Field Contrastive JSON** | 1/14 (7.1%) | **6/6 (100.0%)** | 53.6% | 33.9% | **25.0%** |

Because `75.0%` vs. `71.4%` balanced accuracy reflects **one additional escaped claim (`7/14` vs. `6/14`)** on a 20-item pilot, this table does not establish broad accuracy superiority over Direct Prompting; rather, its value lies in two qualitative diagnostics revealed by the traces:

1. **Why Chain-of-Thought Collapsed on Universal Truths (`0/6` Retention):** Chain-of-Thought generates zero isolated questions, writing one 7-step continuous monologue. On *"Pure gold has atomic number 79"*, Steps 1–5 correctly verify that 79 protons remain constant across solid, liquid, and gas states; yet at Step 7 (*Boundary Conditions*), prompted to look for exceptions, it writes *"However, it does not apply to impure or alloyed forms of gold"* (ignoring that **"Pure gold"** was already stated) and outputs `CONTEXT_DEPENDENT` on **all 6 of 6** Universal Truths. Isolated graph nodes on gold (`Novelty + Entropy + Boundary`) ask whether cosmic location (*Node 1*) or measuring instruments (*Node 2*) alter nuclear proton count; both confirm invariance, preserving `6/6` retention.
2. **Re-Compression Loss on *"The Sun is yellow"*:** Under `Novelty + Entropy + Boundary`, Stage 1 admits emergent axis `hidden_assumptions` (`cosine distance = 0.718`), and Node 1 uncovers that `"The Sun is yellow"` assumes an Earth observer *"without considering the Sun's true spectrum which is predominantly white"* (pilot run) or peaks in green-blue spectrometer bands (20-claim run). Yet Stage 3 rewrites the sentence as *"The Sun is yellow as observed from Earth's atmosphere"*—dropping `"white"` (`32.1%` graph recall $\rightarrow$ `19.6%` final recall across the 14 claims) and labeling its own qualified rewrite `INVARIANT`. Meanwhile, `Unscored Expansion` spends Node 3 on generic spectrophotometer descriptions, `Semantic Novelty Only` drifts into *"what if the Sun stopped emitting light or cooled down?"*, and `4-Field Contrastive JSON` breaks 3B JSON formatting on 13 of 14 claims.

---

### 4.4 Experiment 4: Weight-Space Capture and Scope Limits of LoRA Distillation

Finally, we run two pilot LoRA studies (`8` adapted layers of `Qwen2.5-3B-Instruct`, `learning_rate = 1e-4`) testing how weight updates interact with question expansion and single-pass accuracy:

![Figure 4: Weight-Space Capture Curve](figures/fig4_lora_capture.png)

1. **Single-Frame Dogmatic Adaptation ($N=10$: 6 trained Observed Truths, 2 unseen Observed Truths, 2 Universal controls across `0, 10, 25, 50` steps):**
   * At **`0` steps**, question expansion flips *"The Sun is yellow"* from `INVARIANT` to `CONTEXT_DEPENDENT` (asking at *Q3* about near-vacuum and answering that the solar spectrum shifts to *"bluish-white"*), lifting unseen escape from `0/2` to `1/2` while keeping `2/2` on *"Pure gold has atomic number 79."*
   * At **`10` steps** of training `"The Sun is yellow -> INVARIANT"`, `INVARIANT` log-odds jump from `-2.45` to **`+37.65`** on trained claims and **`+40.91`** on unseen claims, collapsing escape to **`0/6` and `0/2` (`0.0%`)**. The adapted weights corrupt Stage 2 questions into leading confirmations (*Q2: "Could the Sun be intrinsically a yellow star under all conditions...?"*), degrading by `50` steps into circular rationalizations (*"...because it is a yellow star under all conditions"*).
2. **Scope Limits of Offline Frame-Explicit Fine-Tuning ($N=14$: 6 covered Observed Truths, 4 unseen Observed Truths, 4 unseen Universal controls, `50` steps):**
   * Fine-tuning on offline question-expanded targets (*"The Sun emits broadband white light in outer space (~5778 K) and appears yellow from Earth's surface due to atmospheric Rayleigh scattering"*) lifts single-pass Direct escape on **covered** topics from **`3/6 (50.0%)` to `6/6 (100.0%)`** (`4.2%` $\rightarrow$ `91.7%` boundary recall at `123` tokens/query) and preserves *"Pure gold has atomic number 79"* (`INVARIANT`).
   * **Crucial negative boundary:** On **unseen** Observed Truths, escape stays flat at **`2/4 (50.0%)`** (`0.0%` unseen boundary recall), and on unseen Universal Truths retention slips from **`4/4 (100.0%)` to `3/4 (75.0%)`**. Thus, small-sample LoRA distillation memorizes covered multi-frame facts effectively without transferring missing domain physics to unseen topics.

---

## 5. Discussion and Conclusion

Separating **finding falsifying evidence** from **using that evidence to revise a starting claim** yields three concrete takeaways:

1. **Counterfactual Dilution Explains the Evidence-to-Verdict Gap:** Across both `Qwen2.5-3B` (`23/24` symbolic rule vs. `8/24` model verdict) and `Llama-3.2-3B` (`21/24` symbolic rule vs. `10/24` model verdict), scored probing reliably uncovers hidden environmental filters, yet small models fail to propagate those observations into their final answers. Holding evidence fixed proves **when** this happens: `Qwen2.5-7B` achieves **`30/30 (100.0%)`** accuracy when shown a contradicting observation alone ($k=0$), yet drops to **`10/30 (33.3%)`** when that exact observation is surrounded by $k=8$ ordinary baseline-consistent readings (`0/30` on `Qwen2.5-3B` by $k=4$).
2. **Neuro-Symbolic Verification Outperforms End-to-End Summarization:** In structured or interactive domains where observations can be compared deterministically against a baseline reading, replacing LLM re-compression with a 1-line symbolic state-change rule recovers `95.8%` (`23/24`) accuracy on `Qwen2.5-3B` and `87.5%` (`21/24`) on `Llama-3.2-3B` without increasing model size.
3. **Boundaries of Inference Wrappers and Fine-Tuning on Text Priors:** On natural-language claims where no external simulator exists, isolated question graphs avoid Chain-of-Thought's self-induced false doubts on universal definitions (`6/6` vs. `0/6`), yet remain vulnerable to Stage 3 re-compression loss and rapid weight-space capture (`10` LoRA steps), while small-scale LoRA distillation cures covered claims (`6/6`) without generalizing to unseen domains (`2/4`).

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
9. HUTSON, Dylan, VENNEMEYER, Daniel, DESHMUKH, Aneesh, ZHAN, Justin, and JIANG, Tianyu. GuessingGame: Measuring the informativeness of open-ended questions in large language models. In: *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)*. 2025, pp. 17333–17349. Available from: https://aclanthology.org/2025.emnlp-main.876/
10. LIU, Zhuoyang, PENG, Ning, SHEN, Ming, and GAO, Zijun. Causal Discovery Bench: Can LLMs autonomously conduct effective experiments? *arXiv preprint arXiv:2611.09934*. 2026. Available from: https://arxiv.org/abs/2611.09934
11. DIEHL, Megan and LIM, Ser-Nam. Evidence-Inference Reconstruction: When the evidence is recalled but the reasoning goes wrong. *arXiv preprint arXiv:2609.33778*. 2026. Available from: https://arxiv.org/abs/2609.33778
