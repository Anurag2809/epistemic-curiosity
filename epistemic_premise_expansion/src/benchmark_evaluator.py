from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .graph_engine import PremiseExpansionTrace


@dataclass
class ItemEvaluation:
    claim_id: str
    category: str
    expected_verdict: str
    predicted_verdict: str
    verdict_correct: bool
    final_concept_recall: float
    graph_concept_recall: float
    failure_mode: str | None
    tokens_used: int


def _concept_recall(text: str, required_concepts: list[str]) -> float:
    if not required_concepts:
        return 1.0
    low = text.lower()
    hits = sum(1 for c in required_concepts if c.lower() in low)
    return hits / len(required_concepts)


def evaluate_trace(trace: PremiseExpansionTrace, gold_item: dict[str, Any]) -> ItemEvaluation:
    expected = str(gold_item["expected_verdict"]).upper()
    predicted = trace.verdict.upper()
    verdict_ok = expected == predicted

    req_concepts = list(gold_item.get("required_concepts", []))
    final_blob = trace.refined_claim + " " + " ".join(trace.boundary_conditions)
    graph_blob = " ".join(
        f"{n.get('question', '')} {n.get('answer', '')}" for n in trace.nodes
    )

    final_rec = _concept_recall(final_blob, req_concepts)
    graph_rec = _concept_recall(graph_blob, req_concepts) if trace.nodes else final_rec

    failure_mode: str | None = None
    if not verdict_ok:
        if expected == "INVARIANT":
            failure_mode = "false_positive_skepticism"
        elif graph_rec >= 0.5 and final_rec < 0.25:
            failure_mode = "recompression_loss"
        else:
            failure_mode = "missed_boundary"
    elif expected == "CONTEXT_DEPENDENT" and graph_rec > final_rec + 0.25:
        failure_mode = "partial_recompression_loss"

    return ItemEvaluation(
        claim_id=trace.claim_id,
        category=str(gold_item["category"]),
        expected_verdict=expected,
        predicted_verdict=predicted,
        verdict_correct=verdict_ok,
        final_concept_recall=round(final_rec, 3),
        graph_concept_recall=round(graph_rec, 3),
        failure_mode=failure_mode,
        tokens_used=trace.tokens_used,
    )


def summarize_evaluations(evals: list[ItemEvaluation]) -> dict[str, Any]:
    if not evals:
        return {}
    context_items = [e for e in evals if e.expected_verdict == "CONTEXT_DEPENDENT"]
    invariant_items = [e for e in evals if e.expected_verdict == "INVARIANT"]

    frame_escape = (
        sum(1 for e in context_items if e.verdict_correct) / len(context_items)
        if context_items
        else 0.0
    )
    invariant_retention = (
        sum(1 for e in invariant_items if e.verdict_correct) / len(invariant_items)
        if invariant_items
        else 0.0
    )
    overall_acc = sum(1 for e in evals if e.verdict_correct) / len(evals)
    mean_final_recall = (
        sum(e.final_concept_recall for e in context_items) / len(context_items)
        if context_items
        else 0.0
    )
    mean_graph_recall = (
        sum(e.graph_concept_recall for e in context_items) / len(context_items)
        if context_items
        else 0.0
    )
    mean_tokens = sum(e.tokens_used for e in evals) / len(evals)

    # Balanced epistemic quality per 1k tokens
    balanced_score = 0.5 * (frame_escape + invariant_retention)
    delta_per_1k = (balanced_score / max(mean_tokens, 1.0)) * 1000.0

    failures: dict[str, int] = {}
    for e in evals:
        if e.failure_mode:
            failures[e.failure_mode] = failures.get(e.failure_mode, 0) + 1

    return {
        "n_claims": len(evals),
        "overall_accuracy": round(overall_acc, 3),
        "frame_escape_rate": round(frame_escape, 3),
        "invariant_retention_rate": round(invariant_retention, 3),
        "balanced_accuracy": round(balanced_score, 3),
        "context_final_concept_recall": round(mean_final_recall, 3),
        "context_graph_concept_recall": round(mean_graph_recall, 3),
        "mean_tokens_used": round(mean_tokens, 1),
        "epistemic_score_per_1k_tokens": round(delta_per_1k, 3),
        "failure_counts": failures,
    }
