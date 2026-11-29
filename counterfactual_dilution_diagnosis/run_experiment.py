from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR.parent))

from counterfactual_dilution_diagnosis.src.dilution_benchmark import (  # noqa: E402
    MLXSynthesisRuntime,
    MockDilutionRuntime,
    build_fixed_evidence_cases,
    evaluate_dilution_grid,
)


DEFAULT_MODELS = [
    "mlx-community/Qwen2.5-3B-Instruct-4bit",
    "mlx-community/Llama-3.2-3B-Instruct-4bit",
    "mlx-community/Qwen2.5-7B-Instruct-4bit",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-model Counterfactual Dilution experiment.")
    parser.add_argument("--mode", choices=["live", "mock"], default="live")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--n-hidden", type=int, default=30)
    parser.add_argument("--n-invariant", type=int, default=6)
    args = parser.parse_args()

    cases = build_fixed_evidence_cases(n_hidden=args.n_hidden, n_invariant=args.n_invariant, seed=2026)
    results_by_model: dict[str, object] = {}

    if args.mode == "mock":
        results_by_model["mock_model"] = evaluate_dilution_grid(MockDilutionRuntime(), cases)
    else:
        import mlx.core as mx

        for m_id in args.models:
            print(f"\n=== Evaluating Counterfactual Dilution on {m_id} ({len(cases)} worlds) ===")
            rt = MLXSynthesisRuntime(model_id=m_id)
            res = evaluate_dilution_grid(rt, cases)
            results_by_model[m_id] = res
            for k_key, stats in res["dilution_curve"].items():
                print(f"  {k_key}: exact={stats['llm_exact_count']}/{stats['n_worlds']} ({stats['llm_exact_rate']*100:.1f}%) | rev={stats['surface_reversion_rate']*100:.1f}%")
            print("  k=4 position ablation:", res["position_ablation_k4"])
            print("  invariant controls:", res["invariant_controls"])
            del rt
            gc.collect()
            mx.clear_cache()

    out_dir = MODULE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"run_{args.mode}_latest.json"
    out_file.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "module": "counterfactual_dilution_diagnosis",
                "n_hidden_worlds": args.n_hidden,
                "n_invariant_worlds": args.n_invariant,
                "models": results_by_model,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved multi-model dilution report to {out_file}")


if __name__ == "__main__":
    main()
