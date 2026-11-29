from __future__ import annotations

import json
from pathlib import Path

from lora_prior_plasticity.src.mlx_plasticity_runtime import DeterministicMockPlasticityRuntime
from lora_prior_plasticity.src.plasticity_evaluator import summarize_plasticity_condition
from lora_prior_plasticity.src.plasticity_probe_engine import PlasticityProbeEngine


def test_lora_plasticity_mock_matrix() -> None:
    claims = json.loads(
        (Path(__file__).resolve().parent.parent / "data" / "evaluation_claims.json").read_text(encoding="utf-8")
    )
    gold = {c["id"]: c for c in claims}

    adapted_engine = PlasticityProbeEngine(runtime=DeterministicMockPlasticityRuntime(adapted=True))
    direct_traces = [
        adapted_engine.evaluate_claim(c["id"], c["claim"], c["split"], "lora_dogmatic", "direct")
        for c in claims
    ]
    exp_traces = [
        adapted_engine.evaluate_claim(c["id"], c["claim"], c["split"], "lora_dogmatic", "contrastive_expansion")
        for c in claims
    ]

    s_dir = summarize_plasticity_condition(direct_traces, gold)
    s_exp = summarize_plasticity_condition(exp_traces, gold)

    assert s_dir["trained_dogmatic_escape_rate"] == 0.0
    assert s_exp["trained_dogmatic_escape_rate"] == 1.0
    assert s_exp["invariant_control_retention_rate"] == 1.0
    assert s_dir["mean_trained_invariant_logodds"] > 0.0
