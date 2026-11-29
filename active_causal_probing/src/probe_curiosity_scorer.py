from __future__ import annotations

import numpy as np


def score_probe_embedding_novelty(
    candidate_vec: np.ndarray,
    prior_vecs: np.ndarray,
) -> float:
    """Option B: Cosine-distance semantic novelty against previously executed probe questions."""
    if prior_vecs.shape[0] == 0:
        return 1.0
    max_sim = float(np.clip(np.max(prior_vecs @ candidate_vec), -1.0, 1.0))
    return float(np.clip(1.0 - max_sim, 0.0, 1.0))


def score_probe_uncertainty(
    dimension: str,
    posterior: dict[str, float],
    logit_entropy_bits: float,
) -> float:
    """Option A: Combines remaining Bayesian hypothesis probability mass on `dimension` with LLM logit entropy."""
    hyp_mass = float(posterior.get(dimension, 0.0))
    norm_logit = float(np.clip(logit_entropy_bits / 7.0, 0.0, 1.0))
    return float(np.clip(0.65 * (hyp_mass * 3.0) + 0.35 * norm_logit, 0.0, 1.0))


def score_dimension_coverage_rubric(
    dimension: str,
    tested_dimensions: set[str],
) -> float:
    """Option C: Structural boundary coverage rubric penalizing redundant re-probing of falsified axes."""
    return 0.05 if dimension in tested_dimensions else 1.0
