from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


BOUNDARY_PATTERNS = [
    r"\b(outside|inside|vacuum|atmosphere|medium|pressure|altitude|temperature)\b",
    r"\b(observer|reference frame|perspective|sensor|instrument|measured|wavelength|spectrum)\b",
    r"\b(always|never|exception|false|break|under what condition|when does|boundary|limit)\b",
    r"\b(scale|quantum|relativistic|historical|reclassified|convention|definition)\b",
]


@dataclass
class CandidateQuestionScore:
    question: str
    axis_id: str
    novelty_b: float
    uncertainty_a: float
    boundary_c: float
    composite_score: float


def compute_option_b_novelty(
    candidate_vec: np.ndarray,
    explored_vecs: np.ndarray,
    root_vec: np.ndarray,
) -> float:
    """
    Option B: Embedding Novelty gated by root semantic relevance.
    Rewards cosine distance from already-explored questions while preventing off-topic drift.
    """
    root_sim = float(np.clip(np.dot(candidate_vec, root_vec), -1.0, 1.0))
    # Soft gate: keep relevance between [0.25, 1.0] so completely unrelated drift is penalized
    relevance_gate = float(np.clip((root_sim + 0.2) / 0.8, 0.15, 1.0))

    if explored_vecs.shape[0] == 0:
        return relevance_gate

    sims = explored_vecs @ candidate_vec
    max_sim = float(np.clip(np.max(sims), -1.0, 1.0))
    min_cosine_dist = float(np.clip(1.0 - max_sim, 0.0, 1.0))
    return float(np.clip(min_cosine_dist * relevance_gate, 0.0, 1.0))


def normalize_entropy_bits(entropy_bits: float, ceiling_bits: float = 7.0) -> float:
    """Option A: Normalize raw next-token Shannon entropy (bits) into [0, 1]."""
    return float(np.clip(entropy_bits / ceiling_bits, 0.0, 1.0))


def compute_option_c_boundary_score(question: str, axis_id: str) -> float:
    """Option C: Deterministic structural rubric detecting explicit boundary/frame interrogation."""
    q_low = question.lower()
    hits = sum(1 for pat in BOUNDARY_PATTERNS if re.search(pat, q_low))
    high_leverage_axes = {
        "observer_reference_frame",
        "environmental_coupling",
        "counterfactual_boundary",
        "measurement_instrumentation",
        "abstraction_taxonomy",
        "statistical_exceptions",
    }
    axis_bonus = 0.20 if axis_id in high_leverage_axes or axis_id.startswith("emergent:") else 0.05
    raw = (hits / len(BOUNDARY_PATTERNS)) * 0.80 + axis_bonus
    return float(np.clip(raw, 0.0, 1.0))


def weights_for_strategy(strategy: str, depth: int) -> tuple[float, float, float]:
    """Return (w_B, w_A, w_C) for exact ablation or depth-routed hybrid policy."""
    if strategy == "option_b_only":
        return (1.0, 0.0, 0.0)
    if strategy == "option_a_only":
        return (0.0, 1.0, 0.0)
    if strategy == "option_c_only":
        return (0.0, 0.0, 1.0)
    if strategy in ("hybrid_fixed", "hybrid_emergent", "hybrid_emergent_contrastive"):
        # Decision Router: broad semantic novelty early (depth 1), sharper uncertainty + boundary hunting deeper
        if depth <= 1:
            return (0.50, 0.20, 0.30)
        return (0.30, 0.30, 0.40)
    raise ValueError(f"Unknown scoring strategy: {strategy}")
