from __future__ import annotations

import json
from pathlib import Path

from epistemic_premise_expansion.src.benchmark_evaluator import (
    evaluate_trace,
    summarize_evaluations,
)
from epistemic_premise_expansion.src.graph_engine import PremiseExpansionEngine
from epistemic_premise_expansion.src.mlx_runtime import DeterministicMockRuntime


def test_mock_premise_expansion_distinguishes_frame_vs_invariant() -> None:
    runtime = DeterministicMockRuntime()
    engine = PremiseExpansionEngine(runtime=runtime)
    bench_path = Path(__file__).resolve().parent.parent / "data" / "frameshift_bench.json"
    items = {x["id"]: x for x in json.loads(bench_path.read_text(encoding="utf-8"))}

    # 1. Direct baseline under forced prior misses frame-dependent Sun claim in mock
    direct_sun = engine.run(
        claim_id="fs_01",
        claim=items["fs_01"]["claim"],
        strategy="direct",
        forced_prior=True,
    )
    ev_direct = evaluate_trace(direct_sun, items["fs_01"])
    assert not ev_direct.verdict_correct
    assert ev_direct.failure_mode == "missed_boundary"

    # 2. Hybrid emergent expansion uncovers space/white boundary condition
    hybrid_sun = engine.run(
        claim_id="fs_01",
        claim=items["fs_01"]["claim"],
        strategy="hybrid_emergent",
        forced_prior=True,
        max_expansions=3,
    )
    ev_hybrid = evaluate_trace(hybrid_sun, items["fs_01"])
    assert ev_hybrid.verdict_correct
    assert ev_hybrid.final_concept_recall >= 0.5
    assert len(hybrid_sun.nodes) >= 1

    # 3. Invariant control claim is preserved without false-positive skepticism
    hybrid_gold = engine.run(
        claim_id="inv_01",
        claim=items["inv_01"]["claim"],
        strategy="hybrid_emergent",
        forced_prior=True,
        max_expansions=2,
    )
    ev_gold = evaluate_trace(hybrid_gold, items["inv_01"])
    assert ev_gold.verdict_correct
    assert ev_gold.predicted_verdict == "INVARIANT"

    summary = summarize_evaluations([ev_hybrid, ev_gold])
    assert summary["frame_escape_rate"] == 1.0
    assert summary["invariant_retention_rate"] == 1.0
