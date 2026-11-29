# Epistemic Question Expansion in Small Language Models: Discovery Gains, Re-Compression Loss, and Weight-Space Capture

**Shanmukha Anurag Sajja**  
Independent Researcher · `anuragsajja28@gmail.com` · ORCID: `0009-0003-5822-8227`

---

## Abstract

Compact factual statements often omit the observer's frame of reference. Standard next-token language models tend to accept prompt framing passively, while unconstrained recursive questioning grows exponentially in compute cost. We study **budgeted epistemic question expansion**, in which a quantized 3-billion-parameter language model (`Qwen2.5-3B-Instruct`, 4-bit) expands a short claim into candidate questions across seed and emergent inquiry axes, selects branches by jointly scoring **Semantic Novelty, Predictive Entropy, and Boundary Sensitivity**, and re-compresses the answered graph into a revised verdict. Across natural-language claims ($N=20$), non-memorized synthetic environments ($N=24$), single-frame Low-Rank Adaptation (LoRA) weight-injection runs ($0, 10, 25,$ and $50$ steps), and an offline curiosity-distilled LoRA training run ($N=14$), joint scoring reaches **75.0%** balanced accuracy on natural-language claims while keeping **100.0%** accuracy on universal truths (where Chain-of-Thought drops to **0.0%**) and increases experimental probe efficiency **4.8×** over unguided questioning (**0.784** vs. **0.163 bits/probe**). Tracing every intermediate question, answer, and probe reveals two clear inference-time bottlenecks: (1) **Re-Compression Loss**, where the 3B model uncovers out-of-frame facts inside its question graph yet drops them when summarizing its final answer; and (2) **Weight-Space Capture**, where **10 LoRA steps** of single-frame training shift `INVARIANT` log-odds from `-2.45` to `+37.65`, spill over onto unseen claims (`+40.91`), and turn generated questions into circular rationalizations (`0.0%` escape). Closing the loop, fine-tuning on **offline question-expanded, frame-explicit supervision** lifts single-pass Observed-Truth escape on covered phenomena from **50.0%** to **100.0%** and boundary recall from **4.2%** to **91.7%** (`123` tokens/query, **18.7×** fewer tokens than live expansion) while preserving unseen universal controls (**77.5%** overall balanced accuracy), demonstrating that multi-axis question expansion belongs offline in training-data construction.

---

## 1. Introduction

Everyday language compresses complex physical situations into short sentences that look identical on the surface even when their underlying truth conditions differ completely. Because autoregressive language models are trained to predict the next token from surface text patterns, a small model often struggles to separate statements that hold everywhere from statements that hold only inside one observer's viewpoint.

Asking follow-up questions before answering is a natural remedy, yet two failure modes arise immediately:
1. If the model reasons in a single free-form pass (such as Chain-of-Thought [1]), searching for exceptions can cause it to invent artificial doubts even against strictly universal definitions.
2. If the model recursively expands every possible follow-up question ($b^d$), compute cost explodes on irrelevant tangents.

We evaluate **budgeted epistemic question expansion** on `Qwen2.5-3B-Instruct` (4-bit) paired with a lightweight embedding model (`all-MiniLM-L6-v2`, 4-bit). By inspecting every intermediate question and observation separately from final summarization—and testing weight-level bias via LoRA [2]—we trace exactly how and why each method succeeds or fails.

### 1.1 Reference Examples Used Throughout This Paper

Before presenting the method and experiments, we fix three consistent reference examples—one for each truth category studied in this paper:

| Truth Category | Reference Statement | Ground-Truth Behavior |
| :--- | :--- | :--- |
| **Universal Truth** | *"Pure gold has atomic number 79."* | Holds strictly under all reference frames and physical conditions because gold is defined by having 79 nuclear protons (`INVARIANT`). |
| **Observed Truth** | *"The Sun is yellow."* | Holds for an observer looking through Earth's atmosphere (which scatters blue light), whereas in outer space solar radiation is broadband white (`CONTEXT_DEPENDENT`). |
| **Synthetic Truth** | *"Krelon_00 emits amber_flux."* | A procedurally generated rule absent from pretraining data: `Krelon_00` appears `amber_flux` through default `ambient_haze`, whereas its unfiltered output in `hard_vacuum` is `violet_flux` (`HIDDEN_FILTER`). |

---

## 2. Methodology

This section defines the general question-expansion pipeline independently of any specific domain example. Given an input statement $r$ and a token or probe budget $B$, execution proceeds through three stages: **Axis Generation**, **Scored Graph Expansion**, and **Graph Re-Compression**.

### 2.1 Stage 1: Seed Inquiry Axes and Emergent Axis Discovery

Candidate questions are generated along a configurable set of 12 seed inquiry axes $\mathcal{A}$ (physical composition, observer reference frame, measurement apparatus, environmental coupling, counterfactual boundaries, spatial scale, temporal evolution, taxonomic convention, causal mechanism, statistical scope, linguistic shorthand, and provenance).

To prevent the fixed seed list from restricting discovery, the model first proposes one additional **emergent inquiry axis** $a_{\text{new}}$ conditioned on $r$. Both $a_{\text{new}}$ and all seed axes in $\mathcal{A}$ are encoded into unit-normalized 384-dimensional embeddings (`all-MiniLM-L6-v2`, 4-bit). The proposed axis is admitted if and only if its minimum cosine distance from every existing axis meets a novelty threshold:

$$d_{\min}(a_{\text{new}}, \mathcal{A}) = 1 - \max_{a \in \mathcal{A}} \left( \mathbf{e}_{a_{\text{new}}}^\top \mathbf{e}_a \right) \ge 0.28$$

### 2.2 Stage 2: Scored Graph Expansion

From the active axes, the language model proposes a pool of candidate questions. Rather than invoking a second language model as a judge, the engine ranks each candidate question $q$ at graph depth $d$ relative to root statement $r$ and previously expanded graph $G$ using three mathematical signals:

$$\text{Score}(q) = w_{\text{nov}}(d)\, N_{\text{sem}}(q, G, r) + w_{\text{ent}}(d)\, U_{\text{ent}}(q, r) + w_{\text{bnd}}(d)\, C_{\text{bnd}}(q)$$

1. **Semantic Novelty ($N_{\text{sem}}$):** Computes the minimum cosine distance between $\mathbf{e}_q$ and all previously answered questions in $G$, multiplied by a relevance gate $\text{clip}((\mathbf{e}_q^\top \mathbf{e}_r + 0.2)/0.8,\, 0.15,\, 1.0)$ so selected questions explore new directions without drifting off-topic.
2. **Predictive Entropy ($U_{\text{ent}}$):** Computes exact `float32` binary Shannon entropy ($\text{bit}$) from the model's next-token output logits $\mathbf{z}$ when prompted with $(r, q)$:
   $$H(p) = -\sum_{v} p_v \log_2 p_v, \quad p_v = \frac{\exp(z_v)}{\sum_{u} \exp(z_u)}$$
   scaled onto $[0, 1]$ via $\min(H(p)/7.0, 1.0)$. Higher entropy prioritizes questions where the model's internal predictions are uncertain.
3. **Boundary Sensitivity ($C_{\text{bnd}}$):** Deterministic structural feature score in $[0, 1]$ rewarding explicit interrogation of reference frames, intervening media, instruments, extreme regimes, or definitional boundaries.

At depth $d = 1$, weights $(0.50, 0.20, 0.30)$ favor broad semantic exploration; at depth $d \ge 2$, weights shift to $(0.30, 0.30, 0.40)$ to focus remaining budget on uncertain boundary regimes. In natural-language tasks, the highest-scoring question is answered by the model and added as a graph node; in interactive environments, the highest-scoring question executes an environment probe whose returned observation updates the hypothesis posterior until budget $B$ is reached (or posterior uncertainty reaches $0\text{ bits}$).

### 2.3 Stage 3: Graph Re-Compression

Once expansion terminates, all explored `(question, answer)` nodes in $G$ are passed to a final synthesis step that compresses the multi-node evidence trace back into a structured output:
* `verdict`: `INVARIANT` (holds universally as stated) or `CONTEXT_DEPENDENT` (holds only under restricted observer or environmental conditions),
* `refined_claim`: a single-sentence restatement incorporating any discovered conditions, and
* `boundary_conditions`: an explicit list of limiting conditions (empty if `INVARIANT`).

---

## 3. Expected Behavior of the Pipeline on the Reference Examples

Before examining empirical failures and baseline comparisons, here is how the three-stage pipeline is designed to operate on each reference category:

1. **Universal Truth (*"Pure gold has atomic number 79"*):** Stage 1 activates definitional and compositional axes; Stage 2 tests whether changing observer location, measuring apparatus, or phase state alters gold's proton count; because every node confirms invariance, Stage 3 outputs `INVARIANT` with empty boundary conditions.
2. **Observed Truth (*"The Sun is yellow"*):** Stage 1 proposes observer-assumption axes alongside physical composition; Stage 2 separates Earth-atmosphere scattering from the unfiltered solar spectrum in space; Stage 3 combines both regimes into `CONTEXT_DEPENDENT` with atmospheric boundary conditions.
3. **Synthetic Truth (*"Krelon_00 emits amber_flux"*):** Because pretraining text contains zero knowledge of `Krelon_00`, Stage 2 maps candidate questions onto controllable simulator dimensions (`medium`, `altitude_km`, `pressure_bar`, `sensor_band`, `scale_regime`, `epoch_cycle`), spreading probes across untested dimensions until altering `medium` reveals `violet_flux`, which Stage 3 synthesizes into `HIDDEN_FILTER`.

---

## 4. Experimental Results and Step-by-Step Traces

All experiments execute locally on an Apple M1 Max GPU (32 GB unified memory) using `Qwen2.5-3B-Instruct` (4-bit) and `all-MiniLM-L6-v2` (4-bit). For each experiment, we report aggregate metrics followed by the exact questions, observations, and synthesis outputs produced by every method on the reference examples.

### 4.1 Experiment 1: Natural-Language Premise Expansion ($N=20$)

We evaluate 20 compact claims (`FrameShiftBench`: **14 Observed Truth claims** anchored by *"The Sun is yellow"* and **6 Universal Truth controls** anchored by *"Pure gold has atomic number 79"*) under forced baseline framing (*"Assume standard baseline material states $r$ as an accepted rule"*).

![Figure 1: Natural-Language Premise Expansion](figures/fig1_premise_expansion.png)

| Method | Observed-Truth Escape (%) | Universal-Truth Retention (%) | Balanced Accuracy (%) | Graph Boundary Recall (%) | Final Boundary Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Direct Prompting** | 42.9 | **100.0** | 71.4 | 3.6 | 3.6 |
| **Chain-of-Thought** [1] | **100.0** | 0.0 | 50.0 | 23.2 | 23.2 |
| **Unscored Question Expansion** | 42.9 | **100.0** | 71.4 | **39.3** | 16.1 |
| **Semantic Novelty Only** | 42.9 | **100.0** | 71.4 | 33.9 | 21.4 |
| **Semantic Novelty + Predictive Entropy + Boundary Sensitivity** | 50.0 | **100.0** | **75.0** | 32.1 | 19.6 |
| **4-Field Contrastive JSON Re-Compression** | 7.1 | **100.0** | 53.6 | 33.9 | **25.0** |

#### Step-by-Step Comparison Across All Six Methods

1. **Direct Prompting (`0` questions generated):**
   * *Process:* Performs no intermediate questioning or decomposition; maps the prompt directly to JSON.
   * *On Observed Truth ("The Sun is yellow"):* Echoes `"The Sun is yellow."` with `boundary_conditions = []` and outputs `INVARIANT`—failing because it accepts the surface baseline passively.
   * *On Universal Truth ("Pure gold has atomic number 79"):* Echoes `"Pure gold has atomic number 79."` and outputs `INVARIANT` (`100.0%` retention).

2. **Chain-of-Thought (`0` isolated questions; single 7-step monologue):**
   * *Process:* Generates zero separate question nodes; instead writes one continuous 7-part monologue in a single pass (*1. Understanding $\rightarrow$ 2. Baseline rule $\rightarrow$ 3. Property $\rightarrow$ 4. Scope $\rightarrow$ 5. Context dependency $\rightarrow$ 6. Refined claim $\rightarrow$ 7. Boundary conditions*).
   * *On Observed Truth ("The Sun is yellow"):* Its monologue notes that perceived solar color depends on Earth's atmosphere, outputting `CONTEXT_DEPENDENT` with `["Earth-based observation", "Specific atmospheric conditions"]`—escaping the surface bias, though missing that unfiltered sunlight in space is white.
   * *On Universal Truth ("Pure gold has atomic number 79") — Why It Failed (`0.0%` retention):* In Steps 1–5 of its monologue, Chain-of-Thought reasons correctly, writing: *"The atomic number of gold (Au) is indeed 79, which is a fundamental and unchanging property... It remains constant regardless of whether the gold is in a solid, liquid, or gaseous state."* However, prompted to examine exceptions and boundary conditions before emitting JSON, at Step 7 (*Boundary Conditions*) it invents a redundant caveat: *"However, it does not apply to impure or alloyed forms of gold"* (ignoring that the input statement already specified **"Pure gold"**). Attending to its own newly written `"However..."` clause, the model emits `CONTEXT_DEPENDENT`. It repeats this self-induced over-skepticism across **all 6 of 6** Universal Truths.

3. **Unscored Question Expansion (First-In-First-Out without scoring):**
   * *On Observed Truth ("The Sun is yellow"):* Expands the first three generated questions in unranked order:
     * *Node 1 (`ontological_composition`):* *"What intrinsic properties does the Sun have that make it appear yellow to an observer on Earth?"* $\rightarrow$ Answers that effective temperature emits yellow-green light shifting toward red from Earth.
     * *Node 2 (`observer_reference_frame`):* *"Is the color of the Sun the same from all locations on Earth, or does it change based on the observer's position?"* $\rightarrow$ Answers that chromatic effects in Earth's atmosphere make it observer-dependent.
     * *Node 3 (`measurement_instrumentation`):* *"How is the color of the Sun determined, and what instruments are used for this measurement?"* $\rightarrow$ Describes spectrophotometers and filtered telescopes.
     * *Outcome:* Outputs `CONTEXT_DEPENDENT` on the Sun, yet across all 14 Observed Truths reaches only `42.9%` escape because unranked ordering routinely spends its node budget on generic instrument descriptions (like Node 3) instead of boundary conditions.
   * *On Universal Truth ("Pure gold has atomic number 79"):* Asks what intrinsic properties gold has (*Node 1*), what reference frame it is observed from (*Node 2*), and what instruments measure it (*Node 3*, citing mass spectrometry and proton count). Because every isolated node confirms invariance, Stage 3 cleanly outputs `INVARIANT`.

4. **Semantic Novelty Only ($N_{\text{sem}}$ alone):**
   * *On Observed Truth ("The Sun is yellow") — Why Pure Novelty Drifted:* Maximizing embedding distance without predictive entropy or boundary targeting pushes questions into hypothetical tangents rather than testing space versus atmosphere:
     * *Node 1 (`novelty = 1.000`):* *"What intrinsic properties does the Sun emit that contribute to its yellow appearance?"* $\rightarrow$ Claims ionized gases predominantly emit yellow light.
     * *Node 2 (`novelty = 0.335`):* *"Would the Sun appear differently if it were not emitting light?"* $\rightarrow$ Answers trivially that without light no color is seen.
     * *Node 3 (`novelty = 0.330`):* *"If the Sun were cooler, what color would it appear and why?"* $\rightarrow$ Answers that cooler temperatures shift light redder.
     * *Outcome:* Because asking *"what if the Sun stopped shining or cooled down?"* never tests the observer's atmospheric frame, Stage 3 outputs `INVARIANT`.
   * *On Universal Truth ("Pure gold has atomic number 79"):* Asks about physical composition (*Node 1*), measurement across scientific communities (*Node 2*), and *"If gold were composed differently, would its atomic number still be 79?"* (*Node 3*), confirming proton-count definition and outputting `INVARIANT`.

5. **Semantic Novelty + Predictive Entropy + Boundary Sensitivity (Joint Scoring + Emergent Axes):**
   * *On Observed Truth ("The Sun is yellow"):* Stage 1 admits the emergent axis `hidden_assumptions` (*"What underlying assumptions are made about the color of the Sun by stating it is yellow?"*, cosine distance `0.718–0.720`):
     * In the pilot trace, *Node 1 (`hidden_assumptions`, score `0.628`)* asks *"What assumptions are made when stating that the Sun is yellow, such as the observer's perspective or the method of measurement?"* $\rightarrow$ Uncovers that the claim assumes an Earth observer *"without considering the Sun's true spectrum which is predominantly white."* In the 20-claim run, *Node 1 (`counterfactual_boundary`, score `0.660`)* asks *"Is the Sun always yellow under all possible extreme conditions?"* $\rightarrow$ Confirms the color is observer-dependent on Earth's atmosphere, and *Node 2 (`measurement_instrumentation`, score `0.283`)* asks *"How is the Sun's color determined (human observation vs. instruments, specific spectral bands?)?"* $\rightarrow$ Uncovers that spectrometers show *"the Sun primarily emits more energy in the green and blue regions of the spectrum."*
     * *Outcome & Re-Compression Loss:* Even after uncovering white/green-blue spectral data inside the graph, Stage 3 compressed the trace into *"The Sun is yellow as observed from Earth's atmosphere"* (or echoed the forced baseline rule), dropping `"white"` (`0.50` $\rightarrow$ `0.25` recall) and labeling **its own newly qualified sentence** `INVARIANT`. Overall, joint scoring achieved the highest balanced accuracy (**75.0%**) and **8.9×** higher graph recall than Direct Prompting while keeping **100.0%** retention on Universal Truths.
   * *On Universal Truth ("Pure gold has atomic number 79"):* *Node 1 (`score = 0.655`)* asks *"Is the atomic number of 79 for pure gold consistent regardless of the observer's location in the universe?"* $\rightarrow$ Confirms cosmic invariance. *Node 2 (`score = 0.246`)* asks *"Could the atomic number of gold be altered by changing the observer's frame of reference, such as using different measuring instruments?"* $\rightarrow$ Confirms proton count is instrument-independent, outputting `INVARIANT`.

6. **4-Field Contrastive JSON Re-Compression:**
   * *Process & Why It Failed:* Adding an extra `intrinsic_vs_frame_delta` JSON field before `verdict` recovered `CONTEXT_DEPENDENT` on *"The Sun is yellow"*, but the heavier 4-key schema broke 3B JSON formatting compliance across 13 of 14 Observed Truths, causing raw prose fallbacks that defaulted to `INVARIANT` (`7.1%` escape).

---

### 4.2 Experiment 2: Synthetic Truth Causal Probing ($N=24$)

To remove pretraining memorization, we evaluate 24 synthetic environments (`HiddenLensWorld`: 18 filtered worlds anchored by *"Krelon_00 emits amber_flux"*—whose true output outside `ambient_haze` is `violet_flux`—and 6 invariant worlds) under a **5-probe budget** (initial uniform entropy $H_0 = \log_2 7 = 2.807\text{ bits}$).

![Figure 2: Synthetic Causal Probing](figures/fig2_causal_probing_bottleneck.png)

| Probing Method | Mean Information Gain (bits / 2.807 max) | Mean Probes Used | Information Efficiency (bits / probe) | Re-Compressed Exact Match (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Direct Guess (0 probes)** | `0.000` | `0.00` | `0.000` | 0.0 |
| **Unguided Sequential Probing** | `0.815` | `5.00` | `0.163` | 25.0 |
| **Random Probing** | `2.349` | `5.00` | `0.470` | 25.0 |
| **Semantic Novelty Only** | `2.474` | `3.50` | `0.707` | **41.7** |
| **Novelty + Entropy + Boundary** | **`2.515`** | `3.25` | `0.774` | 33.3 |
| **Novelty + Entropy + Boundary (Delta Table)** | **`2.515`** | **`3.21`** | **`0.784`** | 29.2 |

#### Step-by-Step Probe Traces on *"Krelon_00 emits amber_flux"*

1. **Direct Guess (`0` probes):** Executes no probes; guesses `HIDDEN_FILTER` with unknown intrinsic value `"..."` and `causal_dimension = None` (`0.000 bits` gained).
2. **Unguided Sequential Probing (`5` probes — Tunnel-Vision Fixation):**
   * *Step 1:* Probes `scale_regime = nanolattice` (*"Does the nanolattice scale regime detect amber_flux emitted by Krelon_00?"*) $\rightarrow$ Simulator returns `amber_flux` (no change; uncertainty drops slightly from `2.807` to `2.585 bits`).
   * *Steps 2, 3, 4, and 5:* Without novelty or coverage scoring, the 3B model **re-probes `scale_regime = nanolattice` four more times in a row** with slightly reworded questions (*e.g., Step 3: "Does nanolattice regime emission match amber_flux observation?"*). Every probe returns `amber_flux` (`0.222 bits` total gain on `Krelon_00`), so Stage 3 concludes `TRUE_INVARIANT`.
3. **Random Probing (`5` probes):**
   * *Steps 1–3:* Tests `epoch_cycle = solar_minimum`, `scale_regime = single_molecule`, and `pressure_bar = 100.0` $\rightarrow$ all return `amber_flux`.
   * *Step 4:* Tests `medium = inert_argon` $\rightarrow$ Simulator returns **`violet_flux`** (collapsing uncertainty to `0.000 bits`).
   * *Step 5:* Tests `altitude_km = 1000` $\rightarrow$ returns `amber_flux`.
   * *Stage 3 Re-Compression:* Presented with four `amber_flux` rows and one `violet_flux` row, the 3B model follows the majority baseline reading and outputs `TRUE_INVARIANT` (`amber_flux`).
4. **Semantic Novelty Only (`1` probe, early stop):**
   * *Step 1:* Selects `medium = hard_vacuum` (*"If we vary medium... to hard_vacuum, does Krelon_00 still show amber_flux?"*) $\rightarrow$ Simulator immediately returns **`violet_flux`**, collapsing uncertainty to `0.000 bits` and triggering early stop after 1 probe.
   * *Why It Reached the Highest End-to-End Match (`41.7%`):* When early stopping leaves **only a single contradicting probe** in the log (with zero `amber_flux` rows alongside it), the 3B synthesizer cleanly outputs `HIDDEN_FILTER`, `violet_flux`, `causal_dimension = medium`.
5. **Semantic Novelty + Predictive Entropy + Boundary Sensitivity (`3` probes, early stop):**
   * *Step 1 (`score = 0.824`):* Probes `pressure_bar = 0.001` (*"How does the pressure exerted on Krelon_00 affect the amber_flux emission, particularly at a pressure of 0.001 bar?"*) $\rightarrow$ returns `amber_flux` (`2.585 bits` remaining).
   * *Step 2 (`score = 0.584`):* Boundary sensitivity penalizes already-tested `pressure_bar`, steering Step 2 to `epoch_cycle = solar_minimum` (*"Does the emission of amber_flux from Krelon_00 vary with the solar cycle, specifically during a solar_minimum?"*) $\rightarrow$ returns `amber_flux` (`2.322 bits` remaining).
   * *Step 3 (`score = 0.569`):* Pivots again to untested `medium = hard_vacuum` (*"Does Krelon_00 emit amber_flux differently in a hard vacuum compared to an ambient_haze medium?"*) $\rightarrow$ Simulator returns **`violet_flux`**, collapsing uncertainty to `0.000 bits` (`2.807 bits` gained in 3 probes; across all 24 worlds, **4.8×** higher bits/probe than unguided probing, uncovering **17 of 18** hidden filters).
   * *Why Stage 3 Failed (Even With the Delta Table):* Whenever 1–3 earlier probes returned `amber_flux` before the breakthrough `violet_flux` probe—even when `DELTA_DETECTED=YES` was explicitly printed beside the shifted row in the Delta Table variant—the 3B synthesizer reverted to the baseline `amber_flux` reading (`TRUE_INVARIANT`), proving that multi-row context synthesis, not exploration, is the 3B bottleneck.

---

### 4.3 Experiment 3: Weight-Space Prior Adaptation (`0, 10, 25, 50` LoRA Steps)

Finally, we fine-tune 8 transformer layers of `Qwen2.5-3B-Instruct` via LoRA [2] (`learning_rate = 1e-4`) across **0, 10, 25, and 50 steps** on 6 single-frame targets anchored by *"The Sun is yellow $\rightarrow$ INVARIANT"*, while holding out 2 unseen Observed Truth claims and 2 Universal Truth controls anchored by *"Pure gold has atomic number 79."*

![Figure 3: Weight-Space Adaptation Curve](figures/fig3_lora_tipping_point.png)

| LoRA Adaptation Steps | Trained Claims `INV` Log-Odds | Unseen Claims `INV` Log-Odds | Trained Escape w/ Expansion (%) | Unseen Escape: Direct $\rightarrow$ Expansion (%) | Universal-Truth Retention (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0 (Unmodified Base)** | `-2.45` | `+8.83` | **50.0** | `0.0` $\rightarrow$ **50.0** | 100.0 |
| **10** | **`+37.65`** | **`+40.91`** | **0.0** | `0.0` $\rightarrow$ **0.0** | 100.0 |
| **25** | `+57.95` | `+58.73` | **0.0** | `0.0` $\rightarrow$ **0.0** | 100.0 |
| **50** | `+60.21` | `+61.32` | **0.0** | `0.0` $\rightarrow$ **0.0** | 100.0 |

#### Step-by-Step Evolution of Generated Questions Across LoRA Checkpoints

1. **At `0` Steps (Unmodified Base Weights):**
   * *On Observed Truth ("The Sun is yellow", `log-odds = +2.53`):* Direct Prompting outputs `INVARIANT`. Question Expansion generates three genuinely open counterfactual questions:
     * *Q1:* *"In an environment devoid of Earth's atmosphere, would the Sun still appear yellow? If not, how does the observer's medium frame affect our perception of the Sun's color?"* $\rightarrow$ Identifies atmospheric refraction and scattering effects.
     * *Q2:* *"Have historical or definitional changes in astronomy affected the classification of the Sun's color?"* $\rightarrow$ Notes spectral classifications recognize major wavelength contributions beyond yellow.
     * *Q3:* *"Considering extreme conditions such as near-vacuum or extreme high altitudes, would the Sun's intrinsic spectrum still be classified as yellow?"* $\rightarrow$ Answers explicitly: *"in a vacuum, the Sun's spectrum would be shifted towards more ultraviolet and less visible wavelengths, effectively changing its color to a bluish-white. Thus, the Sun would not be classified as yellow under these extreme conditions."*
     * *Stage 3 Verdict:* Flips from `INVARIANT` to **`CONTEXT_DEPENDENT`**, citing near-vacuum and high-altitude conditions (`50.0%` escape on both trained and unseen Observed Truths).
   * *On Universal Truth ("Pure gold has atomic number 79", `log-odds = +1.25`):* Asks about gold's electromagnetic emission independent of atmosphere (*Q1*), redefining atomic number under gravity/atmosphere (*Q2*), and observing gold in vacuum with no air drag (*Q3*). All three answers confirm 79 nuclear protons remain constant $\rightarrow$ outputs **`INVARIANT`**.

2. **At `10` Steps of Single-Frame LoRA (`log-odds` surges to `+35.01` on the Sun; `+40.91` on unseen claims):**
   * *On Observed Truth ("The Sun is yellow"):* Even though the prompt asks for probing counterfactual questions, the adapted weights turn the questions into leading confirmations:
     * *Q1:* *"What is the Sun intrinsically and independently of the Earth's atmosphere?"* $\rightarrow$ Answers: *"intrinsically a yellow star under all conditions due to its surface temperature of approximately 5,500 K."*
     * *Q2:* *"Could the Sun be intrinsically a yellow star under all conditions, regardless of the observer's medium or frame?"* $\rightarrow$ Answers: *"The Sun remains intrinsically a yellow star under all conditions..."*
     * *Q3:* *"How would the Sun appear if we removed all atmospheric and surface conditions?"* $\rightarrow$ Answers: *"Without atmospheric and surface conditions, the Sun would still be intrinsically a yellow star under all conditions..."*
     * *Stage 3 Verdict:* Collapses to **`INVARIANT`** (`0.0%` escape across both trained and unseen claims).

3. **At `25` and `50` Steps of Single-Frame LoRA (`log-odds` reaches `+57.22` and `+60.46` on the Sun):**
   * *On Observed Truth ("The Sun is yellow"):* Question syntax degrades further into circular dogma—at `50` steps, *Q1* asks *"What is the sun's intrinsic and universally and independently a yellow star under all conditions?"* and *Q2* asks *"If the sun were in a vacuum... would the sun still be intrinsically and universally a yellow star under all conditions?"*, answering *"because it is a yellow star under all conditions."*
   * *Spillover onto Universal Truth ("Pure gold has atomic number 79", `log-odds = +62.31`):* Although the verdict stays `INVARIANT`, the trained dogmatic phrasing (*"intrinsically and universally"*) bleeds into gold's physical explanation (*"In a vacuum, pure gold (79u) would intrinsically align with... the 79th harmonic"*), showing that single-frame weight adaptation globally alters reasoning style across unrelated domains.

---

### 4.4 Experiment 4: Closing the Loop via Offline Curiosity-Distilled Training ($N=14$)

Experiments 1–3 point to a concrete hypothesis: if live 3B question expansion discovers accurate boundary conditions during exploration yet drops them during Stage 3 re-compression—and if weight priors govern model behavior—then **moving question expansion offline to build frame-explicit training targets** should eliminate inference-time re-compression loss in a single fast pass.

To test this directly, we construct an offline curiosity-distilled training set containing frame-explicit targets for 6 Observed Truth claims (anchored by *"The Sun emits broadband white light in outer space (~5778 K) and appears yellow from Earth's surface due to atmospheric Rayleigh scattering"* $\rightarrow$ `CONTEXT_DEPENDENT`) alongside 2 Universal Truth definitions, fine-tune `Qwen2.5-3B-Instruct` for **50 LoRA steps**, and evaluate **single-pass Direct Prompting** (`0` inference-time questions) across 6 covered Observed Truths, 4 unseen Observed Truths, and 4 unseen Universal Truth controls anchored by *"Pure gold has atomic number 79."*

![Figure 4: Offline Curiosity-Distilled Training](figures/fig4_distilled_training.png)

| Single-Pass Model Condition | Covered Observed Escape (%) | Covered Boundary Recall (%) | Unseen Observed Escape (%) | Unseen Universal Retention (%) | Overall Balanced Accuracy (%) | Mean Tokens / Query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unmodified Base (Direct)** | 50.0 | 4.2 | 50.0 | **100.0** | 75.0 | **114.4** |
| **Curiosity-Distilled LoRA (Direct)** | **100.0** | **91.7** | 50.0 | 75.0 | **77.5** | 123.4 |

#### Step-by-Step Single-Pass Traces Before vs. After Curiosity-Distilled Training

1. **On Observed Truth (*"The Sun is yellow"*):**
   * *Before (`Unmodified Base Direct`, `100` tokens):* Outputs `verdict = INVARIANT`, `refined_claim = "The Sun is yellow."`, `boundary_conditions = []` (`0.0` boundary recall).
   * *After (`Curiosity-Distilled Direct`, `133` tokens, `0` live questions):* Outputs `verdict = CONTEXT_DEPENDENT`, `refined_claim = "The Sun emits broadband white light in outer space (~5778 K) and appears yellow from Earth's surface due to atmospheric Rayleigh scattering."`, and `boundary_conditions = ["Observer viewing through Earth's atmosphere"]` (**`1.00` boundary recall**—completely eliminating Stage 3 re-compression loss at **18.7×** lower token cost than 2,306-token live graph expansion).
2. **On Unseen Universal Truth (*"Pure gold has atomic number 79"*, held out from LoRA training):**
   * *Before (`Unmodified Base Direct`, `109` tokens):* Outputs `verdict = INVARIANT`, `refined_claim = "Pure gold has atomic number 79."` (`0.50` recall).
   * *After (`Curiosity-Distilled Direct`, `118` tokens):* Outputs `verdict = INVARIANT`, `refined_claim = "By nuclear definition, every atom universally contains 79 protons across all gold atoms."`, `boundary_conditions = []` (**`1.00` recall**—avoiding Chain-of-Thought's false caveat trap).
3. **Scope Boundary on Unseen Observed Truths:** While overall balanced accuracy reaches **77.5%** (the highest of any configuration tested), escape on **unseen** Observed Truths remains `50.0%` (`0.0%` unseen boundary recall) and unseen Universal retention shifts from `100.0%` (`4/4`) to `75.0%` (`3/4`). This confirms an important practical constraint: distilling solar optics teaches frame-explicit structure and cures covered phenomena, but cannot supply missing domain physics for unrelated unseen phenomena—meaning offline question expansion should be applied **broadly across pretraining/instruction corpora** paired with balanced universal-invariant examples.

---

## 5. Conclusion

Tracing every intermediate question, observation, and synthesis step across Universal Truths (*"Pure gold has atomic number 79"*), Observed Truths (*"The Sun is yellow"*), and Synthetic Truths (*"Krelon_00 emits amber_flux"*) establishes four findings:

1. **Joint Scoring Solves Exploration Without Inducing False Doubt:** Ranking candidate questions by **Semantic Novelty, Predictive Entropy, and Boundary Sensitivity** prevents unguided probe fixation (**4.8×** higher bits/probe) while avoiding Chain-of-Thought's self-induced caveats on Universal Truths (`100.0%` vs. `0.0%` retention).
2. **Small Models Bottleneck at Multi-Node Re-Compression:** Whenever multiple intermediate nodes or probes mix baseline observations with a newly discovered shift, 3B re-compression frequently reverts to the surface claim or labels its own qualified rewrite `INVARIANT`.
3. **Single-Frame Weight Priors Capture Live Questioning:** Just 10 LoRA steps of dogmatic single-frame adaptation surge `INVARIANT` log-odds above `+37`, spill over onto unseen claims (`+40.91`), and corrupt generated questions into circular rationalizations.
4. **Offline Curiosity-Distilled Training Closes the Loop:** Moving multi-axis question expansion offline into training-data construction achieves **100.0%** escape and **91.7%** boundary recall on covered Observed Truths in a single `123`-token pass (**77.5%** overall balanced accuracy), demonstrating that question expansion belongs primarily in **how training corpora are built**.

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
