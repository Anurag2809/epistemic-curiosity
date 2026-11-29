# `curiosity_distilled_training`

**Standalone Module — Zero Cross-Module Imports**

## Objective
Closes the empirical loop of the paper: fine-tunes a 50-step MLX LoRA adapter on **offline question-expanded, frame-explicit training pairs** (anchored by *"The Sun emits broadband white light in outer space and appears yellow from Earth's surface due to atmospheric Rayleigh scattering"* alongside universal invariant definitions), then tests **single-pass direct inference** across trained Observed Truths, **unseen held-out Observed Truths**, and **unseen Universal Truth controls**.
