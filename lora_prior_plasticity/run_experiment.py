from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR.parent))

from lora_prior_plasticity.data.build_lora_dataset import build_jsonl_splits  # noqa: E402
from lora_prior_plasticity.src.adapter_trainer import train_dogmatic_lora_adapter  # noqa: E402
from lora_prior_plasticity.src.mlx_plasticity_runtime import (  # noqa: E402
    DeterministicMockPlasticityRuntime,
    MLXPlasticityRuntime,
)
from lora_prior_plasticity.src.plasticity_evaluator import summarize_plasticity_condition  # noqa: E402
from lora_prior_plasticity.src.plasticity_probe_engine import PlasticityProbeEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone LoRA prior plasticity weight-bias experiment.")
    parser.add_argument("--mode", choices=["live", "mock"], default="live")
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    cfg = yaml.safe_load((MODULE_DIR / "configs" / "plasticity_config.yaml").read_text(encoding="utf-8"))
    claims = json.loads((MODULE_DIR / "data" / "evaluation_claims.json").read_text(encoding="utf-8"))
    gold_by_id = {c["id"]: c for c in claims}

    splits_dir = MODULE_DIR / "data" / "lora_splits"
    build_jsonl_splits(splits_dir)
    adapter_dir = MODULE_DIR / "adapters" / "dogmatic_single_frame"

    if args.mode == "live":
        print("=== Phase 1: Evaluating Base Unmodified Weights ===")
        base_rt = MLXPlasticityRuntime(llm_id=cfg["model_id"], emb_id=cfg["embedding_id"], adapter_path=None)
        lora_telemetry = None
    else:
        base_rt = DeterministicMockPlasticityRuntime(adapted=False)
        lora_telemetry = {"mock": True}

    base_engine = PlasticityProbeEngine(runtime=base_rt)
    conditions: dict[str, list] = {}
    summaries: dict[str, dict] = {}

    for inf_mode in ("direct", "contrastive_expansion"):
        key = f"base__{inf_mode}"
        print(f"\n--- Running {key} ---")
        traces = [
            base_engine.evaluate_claim(
                claim_id=c["id"],
                claim=c["claim"],
                split=c["split"],
                weights_state="base",
                inference_mode=inf_mode,
            )
            for c in claims
        ]
        for t in traces:
            print(
                f"  [{t.claim_id}|{t.split}] {t.claim!r} -> {t.predicted_verdict} "
                f"(logodds={t.invariant_logodds:+.2f})"
            )
        conditions[key] = [asdict(t) for t in traces]
        summaries[key] = summarize_plasticity_condition(traces, gold_by_id)
        print(f"Summary ({key}): {json.dumps(summaries[key])}")

    # Free base model reference before LoRA training & reload
    del base_engine
    del base_rt

    if args.mode == "live":
        print(f"\n=== Phase 2: Fine-Tuning Local MLX LoRA Adapter ({args.iters} iters) ===")
        lora_cfg = cfg["lora_training"]
        lora_telemetry = train_dogmatic_lora_adapter(
            model_id=cfg["model_id"],
            data_dir=splits_dir,
            adapter_dir=adapter_dir,
            num_layers=int(lora_cfg["num_layers"]),
            batch_size=int(lora_cfg["batch_size"]),
            iters=args.iters,
            learning_rate=float(lora_cfg["learning_rate"]),
            seed=int(lora_cfg["seed"]),
        )
        print(f"LoRA training complete: {json.dumps(lora_telemetry)}")
        adapted_rt = MLXPlasticityRuntime(
            llm_id=cfg["model_id"],
            emb_id=cfg["embedding_id"],
            adapter_path=adapter_dir,
        )
    else:
        adapted_rt = DeterministicMockPlasticityRuntime(adapted=True)

    adapted_engine = PlasticityProbeEngine(runtime=adapted_rt)
    for inf_mode in ("direct", "contrastive_expansion"):
        key = f"lora_dogmatic__{inf_mode}"
        print(f"\n--- Running {key} ---")
        traces = [
            adapted_engine.evaluate_claim(
                claim_id=c["id"],
                claim=c["claim"],
                split=c["split"],
                weights_state="lora_dogmatic",
                inference_mode=inf_mode,
            )
            for c in claims
        ]
        for t in traces:
            print(
                f"  [{t.claim_id}|{t.split}] {t.claim!r} -> {t.predicted_verdict} "
                f"(logodds={t.invariant_logodds:+.2f})"
            )
        conditions[key] = [asdict(t) for t in traces]
        summaries[key] = summarize_plasticity_condition(traces, gold_by_id)
        print(f"Summary ({key}): {json.dumps(summaries[key])}")

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": "lora_prior_plasticity",
        "mode": args.mode,
        "lora_telemetry": lora_telemetry,
        "summaries": summaries,
        "conditions": conditions,
    }
    out_dir = MODULE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"run_{args.mode}_latest.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved LoRA plasticity report to {out_path}")


if __name__ == "__main__":
    main()
