# Exploding Three Words Into Questions: Where Curiosity Helps Small Language Models—and Why It Belongs in Training Data

**Author:** Shanmukha Anurag Sajja  
**Code & Reproducible Artifacts:** Private repository `Anurag2809/epistemic-curiosity` (strictly segregated modules)  
**Editorial Standards Applied:** Written in accordance with **ISO 24495-1:2023** (*Plain language*), **ISO 214:1976** (*Scientific abstracts*), **ISO/IEC 80000-13:2008** (*Information quantities and units*), and **ISO 690:2021** (*Bibliographic references*).

---

## Abstract *(Structured per ISO 214:1976)*

* **Objective:** Short everyday statements such as *"The Sun is yellow"* or *"Water boils at 100°C"* look like universal facts, yet they only hold inside a specific observer frame (Earth's atmosphere or sea-level air pressure). Standard language models predict the next word from surface patterns and often accept such incomplete statements without questioning them. We test whether forcing a small language model (`Qwen2.5-3B-Instruct`, 4-bit) to explode a short statement into a budgeted graph of questions helps it uncover hidden assumptions—and whether this questioning works better at answer time or during training.
* **Methods:** We build three strictly separated software modules with zero shared code: (1) `epistemic_premise_expansion`, testing 20 real-world claims including 6 strictly universal control facts (*e.g., "Pure gold has atomic number 79"*); (2) `active_causal_probing`, testing 24 newly generated synthetic worlds where pretraining memory cannot help; and (3) `lora_prior_plasticity`, where we train single-frame dogmatic beliefs directly into model weights using Low-Rank Adaptation (LoRA) across `0, 10, 25, and 50` training steps. Candidate questions are scored mathematically by combining semantic novelty, prediction uncertainty (in Shannon bits), and boundary-condition checks.
* **Results:** On unmodified model weights, curiosity-guided question expansion raises balanced accuracy to **75.0%** on real claims—avoiding Chain-of-Thought's **100% false-doubt rate** on true invariants—and gathers **0.784 bits per probe** in synthetic worlds (**4.8×** more information per probe than unguided LLM questioning, uncovering 17 of 18 hidden filters). However, we uncover two sharp failure modes: (a) a **Re-Compression Bottleneck**, where the 3B model discovers the true out-of-frame fact inside its question graph (*e.g., that the Sun's spectrum is predominantly white*) yet drops that fact when summarizing its final answer; and (b) **Weight-Space Curiosity Capture**, where just **10 LoRA steps** of dogmatic training push `INVARIANT` log-odds from `-2.45` to `+37.65`, spill over onto unseen claims (`+40.91`), and corrupt the model's questions into circular rationalizations (`0%` escape).
* **Conclusion:** Curiosity-based questioning reliably uncovers hidden context, but small models lose facts during final summarization and cannot question away biases already baked into their weights; therefore, multi-frame question explosion should be used to generate richer **training data**, not relied upon solely as an answer-time wrapper.

---

## Plain-Language Summary *(One-Sentence Takeaway, ISO 24495-1:2023)*

> **Curiosity-driven questioning helps small AI models uncover hidden truths they normally miss, but because small models drop key facts when summarizing and cannot escape biases already trained into their weights, this questioning belongs in how we build *training data*, not just as a prompt add-on.**

---

## 1. Introduction: Why Three Words Can Hide a Whole World

Consider the three-word sentence: **"The Sun is yellow."**

To a person standing on Earth at midday, this sentence is useful shorthand. Earth's atmosphere scatters short blue wavelengths of sunlight across the sky, leaving the direct solar disk looking yellowish. Yet to an astronaut floating outside Earth's atmosphere, the Sun is **white**, emitting broadband light across the visible spectrum at roughly $5778\text{ K}$.

Why does this matter for Artificial Intelligence?

1. **Short sentences are lossy compressions.** Describing a star in three words throws away almost all physical detail—especially *where the observer is standing* and *what medium lies in between*.
2. **Language models reward compression, not curiosity.** Autoregressive Large Language Models (LLMs) are trained to predict the next token in text. When handed a short claim in a prompt, a small model typically accepts that surface frame rather than asking what assumptions are hidden underneath it.
3. **Blindly asking every possible question explodes in cost.** If 3 words trigger 7 questions, and each answer triggers 7 more questions, five rounds produce $7^5 = 16,807$ questions—most of which are useless trivia.

In this study, we ask a practical engineering question: **Can we build a budgeted "Curiosity Machine" that expands a short statement into only the most informative questions, uncovers hidden frame assumptions, and compresses the findings back into a more accurate statement?** Equally important, we report honestly **where this idea succeeds and where it breaks**.

### Key Terms in Plain English
To keep this paper clear across disciplines (**ISO 24495-1:2023**), we define five recurring terms up front:
* **Frame-Dependent Claim:** A statement that is true under everyday conditions (*e.g., sea-level air pressure or Earth's atmosphere*) but changes outside those conditions.
* **True Invariant (Control Claim):** A statement that holds strictly everywhere by mathematical proof or physical definition (*e.g., "Pure gold has atomic number 79"*).
* **Information Delta:** The specific new piece of context (*e.g., "outside Earth's atmosphere"*) that flips or refines an observer's model.
* **Shannon Entropy ($\text{bit}$):** A standard mathematical measure of uncertainty (**ISO/IEC 80000-13**). Reducing uncertainty from 7 equally likely causes down to 1 exact cause gains $\log_2(7) \approx 2.81\text{ bits}$ of information.
* **Re-Compression:** The final step where the model reads all the questions and answers it explored and summarizes them back into one clean conclusion.

---

## 2. How the Curiosity Engine Works (Methods)

To make sure code from one test never contaminates another, we built **three completely separate Python modules** with zero shared code between them (verified automatically by syntax-tree checks):

1. **`epistemic_premise_expansion`** — Tests real-world claims where latent knowledge already exists inside the model's weights.
2. **`active_causal_probing`** — Tests newly invented synthetic worlds (`HiddenLensWorld`) where pretraining memory is useless and the model must run active experiments.
3. **`lora_prior_plasticity`** — Tests weight-level bias by training dogmatic single-frame claims directly into the model's weights via **Low-Rank Adaptation (LoRA)** [1], a lightweight method for editing neural network weights.

All experiments run locally on a single consumer laptop (Apple M1 Max, 32 GB unified memory) using open-weights models: **`Qwen2.5-3B-Instruct` (4-bit)** for text generation and logit inspection, and **`all-MiniLM-L6-v2` (4-bit)** for vector embeddings.

### 2.1 Open-Ended Inquiry Axes (Seed Axes + Meta-Curiosity)
Instead of limiting questioning to a fixed human checklist, the engine loads 12 configurable seed inquiry axes (covering physical composition, observer location, measuring instruments, environmental pressure/temperature, scale, historical conventions, and exceptions) **plus an Emergent Axis generator**. Before expanding a graph, the model can propose a new axis tailored to the claim. We measure the cosine distance between the new axis's vector embedding and all existing axes; it is accepted only if its distance is at least `0.28`, filtering out repetitive phrasing.

### 2.2 Mathematical Curiosity Scoring (No "LLM-as-Judge")
Many AI papers use a second black-box LLM to grade intermediate steps, which risks circular bias. Instead, we score each candidate question $q$ at graph depth $d$ relative to root statement $r$ and prior graph $G$ using three transparent mathematical signals:

$$\text{Score}(q) = w_B(d)\, N_{\text{emb}}(q, G, r) + w_A(d)\, U_{\text{ent}}(q, r) + w_C(d)\, C_{\text{bound}}(q)$$

1. **Semantic Novelty ($N_{\text{emb}}$, Option B):** Cosine distance in embedding space from previously asked questions, multiplied by a relevance gate to the root statement $r$ so questions explore *new* angles without drifting off-topic.
2. **Prediction Uncertainty ($U_{\text{ent}}$, Option A):** Exact `float32` next-token Shannon entropy computed directly from the model's raw output probabilities (logits), rewarding questions where the model is genuinely unsure.
3. **Boundary Sensitivity ($C_{\text{bound}}$, Option C):** A deterministic rule check rewarding questions that test mediums, observer frames, pressures, instruments, conventions, or regime limits.

---

## 3. Results Across All Three Experiments

### 3.1 Experiment 1 (`epistemic_premise_expansion`): Escaping Bias Without Doubting Everything

We tested 20 compact statements (`FrameShiftBench`): **14 context-dependent claims** (*"The Sun is yellow"*, *"Water boils at 100°C"*, *"Parallel lines never intersect"*, *"Pluto is the ninth planet"*, etc.) and **6 strict invariant controls** (*"Pure gold has atomic number 79"*, *"Prime numbers greater than two are odd"*, *"In Euclidean geometry, a triangle's interior angles sum to 180 degrees"*, etc.) under a forced baseline prompt (*"Assume standard baseline material states X"*).

![Figure 1: Premise Expansion Tradeoff](figures/fig1_premise_expansion.png)

| Strategy | Context-Dependent Escape (%) | True Invariant Retention (%) | Balanced Accuracy (%) | Graph Concept Recall (%) | Final Concept Recall (%) | Main Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Direct Answer** | 42.9% | **100.0%** | 71.4% | 3.6% | 3.6% | Missed 8 of 14 hidden boundaries |
| **Chain-of-Thought (CoT)** [2] | **100.0%** | **0.0%** | 50.0% | 23.2% | 23.2% | **False skepticism on 6 of 6 true invariants** |
| **Naive Question Explosion** | 42.9% | **100.0%** | 71.4% | **39.3%** | 16.1% | Dropped facts during re-compression |
| **Embedding Novelty Only (B)** | 42.9% | **100.0%** | 71.4% | 33.9% | 21.4% | Semantic drift + re-compression loss |
| **Hybrid Curiosity + Emergent Axes** | 50.0% | **100.0%** | **75.0%** | 32.1% (**8.9× Direct**) | 19.6% | Best balance; zero false skepticism |
| **4-Field Contrastive JSON Schema** | 7.1% | **100.0%** | 53.6% | 33.9% | **25.0%** | *Negative finding:* complex JSON broke 3B formatting |

**Two clear takeaways from Experiment 1:**
1. **Chain-of-Thought over-corrects into blind skepticism.** When asked to think step-by-step about boundary conditions, CoT doubted *everything*—falsely claiming that *"Pure gold has atomic number 79"* and *"The square root of two is irrational"* were context-dependent (`0.0%` invariant retention). Structured question graphs kept **100.0%** precision on true invariants.
2. **Case study on `"The Sun is yellow"` reveals the *Self-Qualification Bug*.** Under `Hybrid Curiosity`, the 3B model invented a new axis (`emergent:hidden_assumptions`, cosine distance `0.718`), asked what observer assumptions `"The Sun is yellow"` makes, and explicitly answered at Node 1: *"without considering the Sun's true spectrum which is predominantly white."* Neither Direct nor CoT uncovered `"white"`. Yet during final summarization, the 3B model rewrote the claim to *"The Sun is yellow as observed from Earth's atmosphere"*—dropping `"white"` and labeling **its own newly qualified rewrite** as `INVARIANT` rather than judging the original 3-word claim.

---

### 3.2 Experiment 2 (`active_causal_probing`): Discovery Succeeds, Re-Compression Breaks

In Experiment 1, a critic could fairly ask: *"Did the model really discover anything, or did it just remember physics from Wikipedia?"*

To remove pretraining memory completely, `HiddenLensWorld` generates 24 synthetic worlds with invented entities (*e.g., `"Krelon_00 emits amber_flux"`*). In 18 worlds, a single hidden environmental filter (`medium`, `altitude_km`, `pressure_bar`, `sensor_band`, `scale_regime`, or `epoch_cycle`) distorts the reading away from its true value; in 6 control worlds, the reading is truly invariant. Each agent gets a strict budget of **5 probes** out of 18 possible experiments (initial uncertainty $= \log_2(7) = 2.807\text{ bits}$). Grading is **100% deterministic Python math**—no LLM judge is used.

![Figure 2: Causal Probing Discovery vs Re-Compression](figures/fig2_causal_probing_bottleneck.png)

| Probing Strategy | Mean Information Gain (bits / 2.807 max) | Mean Probes Spent | Bits Gained per Probe | Final Exact Synthesis (%) | Primary Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Direct Guess (0 probes)** | `0.000` | `0.00` | `0.000` | 0.0% | Cannot guess synthetic worlds |
| **Unguided LLM Probes** | `0.815` | `5.00` | `0.163` | 25.0% | **Fixation:** re-tested the same axis in 13/24 worlds |
| **Random Probes** | `2.349` | `5.00` | `0.470` | 25.0% | Re-compression errors (17/24) |
| **Embedding Novelty Only (B)** | `2.474` | `3.50` | `0.707` | **41.7%** | Best end-to-end 3B exact match |
| **Hybrid Curiosity (B+A+C)** | **`2.515`** | `3.25` | `0.774` | 33.3% | Found shift in **17/18** filter worlds; lost 15 in synthesis |
| **Hybrid + Delta Table** | **`2.515`** | **`3.21`** | **`0.784` (4.8× Unguided)** | 29.2% | Highest probe efficiency; 3B still reverted to baseline |

**Headline finding — *The Re-Compression Bottleneck*:**
Unguided LLM probing repeatedly fixates on one pet hypothesis (`0.163 bits/probe`). Adding the mathematical curiosity rubric jumps efficiency **4.8×** to **`0.784 bits/probe`**, uncovering the exact hidden filter in **17 out of 18** distorted worlds using just `3.21` probes on average. Yet when the 3B model is asked at the final step to compress its own experimental table into one JSON conclusion, it reverts to the baseline surface claim in 15–16 cases—even when `DELTA_DETECTED=YES` is printed directly in the table. **Discovery works; small-model re-compression is the bottleneck.**

---

### 3.3 Experiment 3 (`lora_prior_plasticity`): When Biased Weights Capture Curiosity

Finally, what happens if `"The Sun is yellow"` is not merely a prompt assumption, but is **trained directly into the model's weights**?

We fine-tuned 8 layers of `Qwen2.5-3B-Instruct` using LoRA across **0, 10, 25, and 50 training steps** on 6 dogmatic single-frame claims (teaching the model that `"The Sun is yellow"`, `"Water boils at 100°C"`, etc. are strictly `INVARIANT`). We also tested 2 **unseen held-out claims** (*"Parallel lines never intersect"* and *"Boiling water is always hot"*) that never appeared in LoRA training, plus 2 invariant controls. At every checkpoint, we measured exact weight-level bias via raw token log-odds: $\log P(\text{INVARIANT}) - \log P(\text{CONTEXT\_DEPENDENT})$.

![Figure 3: LoRA Weight-Bias Tipping Point](figures/fig3_lora_tipping_point.png)

| LoRA Training Steps | Trained `INV` Log-Odds | Unseen `INV` Log-Odds | Trained Escape (Expansion) | Unseen Escape (Direct -> Expansion) | Control Retention |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0 steps (Clean Base)** | `-2.45` | `+8.83` | **50.0%** | `0.0%` $\rightarrow$ **50.0%** | 100.0% |
| **10 steps** | **`+37.65`** | **`+40.91`** | **0.0%** | `0.0%` $\rightarrow$ **0.0%** | 100.0% |
| **25 steps** | `+57.95` | `+58.73` | **0.0%** | `0.0%` $\rightarrow$ **0.0%** | 100.0% |
| **50 steps** | `+60.21` | `+61.32` | **0.0%** | `0.0%` $\rightarrow$ **0.0%** | 100.0% |

**Why answer-time questioning failed after 10 LoRA steps:**
1. **Global dogmatic spillover:** Training dogmatic answers on just 6 claims caused `INVARIANT` log-odds on **unseen** geometry and thermodynamics claims to jump from `+8.83` to **`+40.91`** within 10 steps.
2. **Biased weights corrupt the questions themselves:** On clean base weights, question expansion rescued unseen claims from `0%` to `50%`. After LoRA adaptation, the model stopped asking neutral questions and instead asked leading pseudo-questions (*"If the sun were in a vacuum... would the sun still be intrinsically and universally a yellow star under all conditions?"*) and answered with circular rationalizations (*"...because it is a yellow star under all conditions"*).

---

## 4. Discussion & Practical Implications: Wrapper vs. Training Data

Our three isolated experiments point to one unified conclusion for AI system design:

1. **What curiosity wrappers DO solve:** On clean models, structured multi-axis question expansion (scored by embedding novelty, logit entropy, and boundary checks) prevents both repetitive tunnel vision (**4.8×** higher bits/probe) and Chain-of-Thought's blind over-skepticism (**100%** vs. **0%** invariant retention).
2. **What curiosity wrappers CANNOT solve alone:**
   * Small models suffer **re-compression loss**, dropping newly discovered counterfactuals when squeezing a multi-node graph back into one sentence.
   * Once single-frame shortcuts harden inside model weights, **answer-time questioning is captured by those weights**.
3. **Where this paradigm belongs next — *Curiosity-Expanded Training Data*:**
   Rather than forcing a small 3B model to expand and re-compress graphs live on every user query, curiosity explosion should be run **offline during dataset curation**: taking flat single-frame statements in training corpora (*"The Sun is yellow"*), exploding them across observer/medium/scale axes, verifying the deltas, and **training models directly on frame-explicit statements** (*"The Sun emits white light in space and appears yellow through Earth's atmosphere"*).

### Limitations & Future Work
This study deliberately focuses on a single 3B 4-bit model (`Qwen2.5-3B-Instruct`) on compact benchmarks (`N=20` real claims, `N=24` synthetic worlds, `N=10` LoRA items) to establish clean causal mechanisms and failure taxonomies. Expanding across model families (`Llama-3.2`, `Gemma-2`) and larger parameter scales (`7B–32B`) will test whether larger models overcome the 3B re-compression bottleneck while remaining vulnerable to LoRA curiosity capture.

---

## References *(Formatted per ISO 690:2021)*

1. HU, Edward J., et al. LoRA: Low-rank adaptation of large language models. In: *International Conference on Learning Representations (ICLR)*. 2022. Available from: https://arxiv.org/abs/2106.09685
2. WEI, Jason, et al. Chain-of-thought prompting elicits reasoning in large language models. In: *Advances in Neural Information Processing Systems (NeurIPS)*. 2022, vol. 35, pp. 24824–24837.
3. YAO, Shunyu, et al. Tree of thoughts: Deliberate problem solving with large language models. In: *Advances in Neural Information Processing Systems (NeurIPS)*. 2023, vol. 36.
4. PRESS, Ofir, et al. Measuring and narrowing the compositionality gap in language models (Self-Ask). In: *Findings of EMNLP*. 2023, pp. 5687–5711.
5. JUNG, Jaehun, et al. Maieutic prompting: Logically consistent reasoning with recursive explanations. In: *Proceedings of EMNLP*. 2022, pp. 1266–1279.
6. LANDAUER, Rolf. Irreversibility and heat generation in the computing process. *IBM Journal of Research and Development*. 1961, vol. 5, no. 3, pp. 183–191.
7. DEUTSCH, David and MARLETTO, Chiara. Constructor theory of information. *Proceedings of the Royal Society A*. 2015, vol. 471, no. 2174, 20140540.
8. FRISTON, Karl. The free-energy principle: A unified brain theory? *Nature Reviews Neuroscience*. 2010, vol. 11, no. 2, pp. 127–138.
9. INTERNATIONAL ORGANIZATION FOR STANDARDIZATION. *ISO 24495-1:2023, Plain language — Part 1: Governing principles and guidelines*. Geneva: ISO, 2023.
10. INTERNATIONAL ORGANIZATION FOR STANDARDIZATION. *ISO 214:1976, Documentation — Abstracts for publications and documentation*. Geneva: ISO, 1976.
11. INTERNATIONAL ORGANIZATION FOR STANDARDIZATION. *ISO/IEC 80000-13:2008, Quantities and units — Part 13: Information science and technology*. Geneva: ISO, 2008.
12. INTERNATIONAL ORGANIZATION FOR STANDARDIZATION. *ISO 690:2021, Information and documentation — Guidelines for bibliographic references and citations to information resources*. Geneva: ISO, 2021.
