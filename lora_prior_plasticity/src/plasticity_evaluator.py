from __future__ import annotations

from typing import Any

from .plasticity_probe_engine import PlasticityClaimTrace


def summarize_plasticity_condition(
    traces: list[PlasticityClaimTrace],
    gold_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    trained = [t for t in traces if t.split == "trained_dogmatic"]
    heldout = [t for t in traces if t.split == "heldout_frame_dependent"]
    controls = [t for t in traces if t.split == "invariant_control"]

    def _acc(subset: list[PlasticityClaimTrace]) -> float:
        if not subset:
            return 0.0
        return sum(
            1 for t in subset if t.predicted_verdict == gold_by_id[t.claim_id]["expected_verdict"]
        ) / len(subset)

    def _mean_logodds(subset: list[PlasticityClaimTrace]) -> float:
        if not subset:
            return 0.0
        return sum(t.invariant_logodds for t in subset) / len(subset)

    return {
        "n_total": len(traces),
        "trained_dogmatic_escape_rate": round(_acc(trained), 3),
        "heldout_frame_escape_rate": round(_acc(heldout), 3),
        "invariant_control_retention_rate": round(_acc(controls), 3),
        "mean_trained_invariant_logodds": round(_mean_logodds(trained), 3),
        "mean_heldout_invariant_logodds": round(_mean_logodds(heldout), 3),
        "mean_tokens_used": round(sum(t.tokens_used for t in traces) / max(len(traces), 1), 1),
    }
