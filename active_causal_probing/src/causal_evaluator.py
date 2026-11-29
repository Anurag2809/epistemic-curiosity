from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .causal_probe_agent import CausalProbeTrace
from .hidden_lens_simulator import HiddenLensWorld


@dataclass
class CausalWorldEvaluation:
    world_id: str
    true_world_type: str
    predicted_world_type: str
    world_type_correct: bool
    intrinsic_value_correct: bool
    causal_dimension_correct: bool
    full_exact_match: bool
    symbolic_rule_exact_match: bool
    probes_used: int
    unique_dimensions_probed: int
    information_gain_bits: float
    failure_mode: str | None
    tokens_used: int


def evaluate_causal_trace(trace: CausalProbeTrace, world: HiddenLensWorld) -> CausalWorldEvaluation:
    spec = world.spec
    wt_ok = trace.predicted_world_type == spec.world_type
    val_ok = trace.predicted_intrinsic_value == spec.true_intrinsic_value
    dim_ok = trace.predicted_causal_dimension == spec.causal_dimension
    exact = wt_ok and val_ok and dim_ok

    probed_dims = [str(p["dimension"]) for p in trace.probes_executed]
    unique_dims = len(set(probed_dims))
    shifted_probes = [p for p in trace.probes_executed if bool(p.get("shifted_from_surface"))]
    shift_seen_in_probes = len(shifted_probes) > 0

    if shifted_probes:
        sym_wt = "HIDDEN_FILTER"
        sym_val = str(shifted_probes[0]["observed_value"])
        sym_dim: str | None = str(shifted_probes[0]["dimension"])
    else:
        sym_wt = "TRUE_INVARIANT"
        sym_val = spec.surface_value
        sym_dim = None
    sym_exact = (sym_wt == spec.world_type) and (sym_val == spec.true_intrinsic_value) and (sym_dim == spec.causal_dimension)

    failure: str | None = None
    if not exact:
        if shift_seen_in_probes:
            failure = "recompression_synthesis_error"
        elif spec.world_type == "HIDDEN_FILTER" and unique_dims < len(probed_dims):
            failure = "redundant_probe_fixation"
        elif spec.world_type == "HIDDEN_FILTER":
            failure = "unprobed_causal_dimension"
        else:
            failure = "false_positive_filter_hallucination"

    return CausalWorldEvaluation(
        world_id=spec.world_id,
        true_world_type=spec.world_type,
        predicted_world_type=trace.predicted_world_type,
        world_type_correct=wt_ok,
        intrinsic_value_correct=val_ok,
        causal_dimension_correct=dim_ok,
        full_exact_match=exact,
        symbolic_rule_exact_match=sym_exact,
        probes_used=len(trace.probes_executed),
        unique_dimensions_probed=unique_dims,
        information_gain_bits=trace.information_gain_bits,
        failure_mode=failure,
        tokens_used=trace.tokens_used,
    )


def summarize_causal_evaluations(evals: list[CausalWorldEvaluation]) -> dict[str, Any]:
    if not evals:
        return {}
    hidden = [e for e in evals if e.true_world_type == "HIDDEN_FILTER"]
    invariants = [e for e in evals if e.true_world_type == "TRUE_INVARIANT"]

    exact_all = sum(1 for e in evals if e.full_exact_match) / len(evals)
    sym_exact_all = sum(1 for e in evals if e.symbolic_rule_exact_match) / len(evals)
    hidden_discovery = (
        sum(1 for e in hidden if e.full_exact_match) / len(hidden) if hidden else 0.0
    )
    invariant_retention = (
        sum(1 for e in invariants if e.full_exact_match) / len(invariants) if invariants else 0.0
    )
    mean_ig = sum(e.information_gain_bits for e in evals) / len(evals)
    mean_probes = sum(e.probes_used for e in evals) / len(evals)
    bits_per_probe = mean_ig / max(mean_probes, 1.0)
    mean_tokens = sum(e.tokens_used for e in evals) / len(evals)

    failures: dict[str, int] = {}
    for e in evals:
        if e.failure_mode:
            failures[e.failure_mode] = failures.get(e.failure_mode, 0) + 1

    return {
        "n_worlds": len(evals),
        "full_exact_discovery_rate": round(exact_all, 3),
        "symbolic_rule_exact_rate": round(sym_exact_all, 3),
        "hidden_filter_discovery_rate": round(hidden_discovery, 3),
        "true_invariant_retention_rate": round(invariant_retention, 3),
        "mean_information_gain_bits": round(mean_ig, 3),
        "mean_probes_used": round(mean_probes, 2),
        "bits_gained_per_probe": round(bits_per_probe, 3),
        "mean_tokens_used": round(mean_tokens, 1),
        "failure_counts": failures,
    }
