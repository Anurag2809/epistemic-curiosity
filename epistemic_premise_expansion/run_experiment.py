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

from epistemic_premise_expansion.src.benchmark_evaluator import (  # noqa: E402
    evaluate_trace,
    summarize_evaluations,
)
from epistemic_premise_expansion.src.graph_engine import PremiseExpansionEngine  # noqa: E402
from epistemic_premise_expansion.src.mlx_runtime import (  # noqa: E402
    DeterministicMockRuntime,
    MLXLocalRuntime,
)


PILOT_IDS = {"fs_01", "fs_02", "fs_03", "fs_04", "sh_01", "sh_03", "inv_01", "inv_02", "inv_03"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone epistemic_premise_expansion benchmark.")
    parser.add_argument("--mode", choices=["pilot", "full", "mock"], default="pilot")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[
            "direct",
            "cot",
            "naive_explosion",
            "option_b_only",
            "hybrid_emergent",
            "hybrid_emergent_contrastive",
        ],
    )
    parser.add_argument("--token-budget", type=int, default=2200)
    parser.add_argument("--max-expansions", type=int, default=4)
    parser.add_argument("--forced-prior", action="store_true", default=True)
    args = parser.parse_args()

    bench_path = MODULE_DIR / "data" / "frameshift_bench.json"
    all_items = json.loads(bench_path.read_text(encoding="utf-8"))
    items = [x for x in all_items if x["id"] in PILOT_IDS] if args.mode == "pilot" else all_items

    runtime = DeterministicMockRuntime() if args.mode == "mock" else MLXLocalRuntime()
    engine = PremiseExpansionEngine(runtime=runtime)

    report: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": "epistemic_premise_expansion",
        "mode": args.mode,
        "forced_prior": args.forced_prior,
        "token_budget": args.token_budget,
        "max_expansions": args.max_expansions,
        "summaries": {},
        "traces": {},
    }

    for strat in args.strategies:
        print(f"\n=== Running strategy: {strat} ({len(items)} claims) ===")
        evals = []
        strat_traces = []
        for item in items:
            trace = engine.run(
                claim_id=item["id"],
                claim=item["claim"],
                strategy=strat,
                token_budget=args.token_budget,
                max_expansions=args.max_expansions,
                forced_prior=args.forced_prior,
            )
            ev = evaluate_trace(trace, item)
            evals.append(ev)
            strat_traces.append({"trace": asdict(trace), "evaluation": asdict(ev)})
            status_tag = "OK" if ev.verdict_correct else f"FAIL({ev.failure_mode})"
            print(
                f"  [{item['id']}] {item['claim']!r} -> pred={ev.predicted_verdict} "
                f"(exp={ev.expected_verdict}) [{status_tag}] toks={ev.tokens_used}"
            )
        summary = summarize_evaluations(evals)
        report["summaries"][strat] = summary  # type: ignore[index]
        report["traces"][strat] = strat_traces  # type: ignore[index]
        print(f"Summary ({strat}): {json.dumps(summary)}")

    out_dir = MODULE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"run_{args.mode}_latest.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full experiment report to {out_file}")


if __name__ == "__main__":
    main()
