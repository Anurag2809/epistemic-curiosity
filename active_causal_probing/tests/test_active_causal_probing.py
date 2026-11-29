from __future__ import annotations

from active_causal_probing.src.causal_evaluator import (
    evaluate_causal_trace,
    summarize_causal_evaluations,
)
from active_causal_probing.src.causal_probe_agent import ActiveCausalProbeAgent
from active_causal_probing.src.hidden_lens_simulator import generate_benchmark_worlds
from active_causal_probing.src.mlx_probe_runtime import DeterministicMockProbeRuntime


def test_hidden_lens_curiosity_beats_direct_and_naive_in_mock() -> None:
    worlds, _ = generate_benchmark_worlds(n_worlds=8, seed=2026)
    runtime = DeterministicMockProbeRuntime()
    agent = ActiveCausalProbeAgent(runtime=runtime)

    direct_evals = [
        evaluate_causal_trace(agent.run_episode(w, strategy="direct_guess", probe_budget=5), w)
        for w in worlds
    ]
    naive_evals = [
        evaluate_causal_trace(agent.run_episode(w, strategy="naive_llm_probes", probe_budget=5), w)
        for w in worlds
    ]
    hybrid_evals = [
        evaluate_causal_trace(agent.run_episode(w, strategy="hybrid_curiosity", probe_budget=5), w)
        for w in worlds
    ]

    s_direct = summarize_causal_evaluations(direct_evals)
    s_naive = summarize_causal_evaluations(naive_evals)
    s_hybrid = summarize_causal_evaluations(hybrid_evals)

    assert s_direct["hidden_filter_discovery_rate"] == 0.0
    assert s_hybrid["hidden_filter_discovery_rate"] > s_naive["hidden_filter_discovery_rate"]
    assert s_hybrid["mean_information_gain_bits"] > s_naive["mean_information_gain_bits"]
    assert s_hybrid["true_invariant_retention_rate"] == 1.0
