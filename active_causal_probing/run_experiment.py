from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR.parent))

from active_causal_probing.src.causal_evaluator import (  # noqa: E402
    evaluate_causal_trace,
    summarize_causal_evaluations,
)
from active_causal_probing.src.causal_probe_agent import ActiveCausalProbeAgent  # noqa: E402
from active_causal_probing.src.hidden_lens_simulator import generate_benchmark_worlds  # noqa: E402
from active_causal_probing.src.mlx_probe_runtime import (  # noqa: E402
    DeterministicMockProbeRuntime,
    MLXProbeRuntime,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone active_causal_probing benchmark.")
    parser.add_argument("--mode", choices=["pilot", "full", "mock"], default="pilot")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[
            "direct_guess",
            "random_probes",
            "naive_llm_probes",
            "option_b_only",
            "hybrid_curiosity",
            "hybrid_curiosity_contrastive",
        ],
    )
    parser.add_argument("--probe-budget", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--model-id", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    parser.add_argument("--output-suffix", default="")
    args = parser.parse_args()

    n_worlds = 8 if args.mode in ("pilot", "mock") else 24
    worlds, _ = generate_benchmark_worlds(n_worlds=n_worlds, seed=args.seed)
    runtime = (
        DeterministicMockProbeRuntime()
        if args.mode == "mock"
        else MLXProbeRuntime(llm_id=args.model_id)
    )
    agent = ActiveCausalProbeAgent(runtime=runtime)

    report: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": "active_causal_probing",
        "model_id": args.model_id,
        "mode": args.mode,
        "n_worlds": n_worlds,
        "probe_budget": args.probe_budget,
        "summaries": {},
        "traces": {},
    }

    for strat in args.strategies:
        print(f"\n=== Running causal probing strategy: {strat} ({n_worlds} synthetic worlds) ===")
        evals = []
        strat_traces = []
        for w in worlds:
            trace = agent.run_episode(w, strategy=strat, probe_budget=args.probe_budget, seed=args.seed)
            ev = evaluate_causal_trace(trace, w)
            evals.append(ev)
            strat_traces.append({"world_spec": asdict(w.spec), "trace": asdict(trace), "evaluation": asdict(ev)})
            tag = "EXACT" if ev.full_exact_match else f"FAIL({ev.failure_mode})"
            print(
                f"  [{w.spec.world_id}] {w.spec.naive_claim!r} (truth={w.spec.world_type}:{w.spec.causal_dimension}->{w.spec.true_intrinsic_value}) "
                f"-> pred={trace.predicted_world_type}:{trace.predicted_causal_dimension}->{trace.predicted_intrinsic_value} "
                f"[{tag}] probes={ev.probes_used} IG={ev.information_gain_bits:.2f}b"
            )
        summary = summarize_causal_evaluations(evals)
        report["summaries"][strat] = summary  # type: ignore[index]
        report["traces"][strat] = strat_traces  # type: ignore[index]
        print(f"Summary ({strat}): {json.dumps(summary)}")

    out_dir = MODULE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"run_{args.mode}{args.output_suffix}_latest.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full causal probing report to {out_file}")


if __name__ == "__main__":
    main()
