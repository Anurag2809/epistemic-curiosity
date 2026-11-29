from __future__ import annotations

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
from lora_prior_plasticity.src.mlx_plasticity_runtime import MLXPlasticityRuntime  # noqa: E402
from lora_prior_plasticity.src.plasticity_evaluator import summarize_plasticity_condition  # noqa: E402
from lora_prior_plasticity.src.plasticity_probe_engine import PlasticityProbeEngine  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((MODULE_DIR / "configs" / "plasticity_config.yaml").read_text(encoding="utf-8"))
    claims = json.loads((MODULE_DIR / "data" / "evaluation_claims.json").read_text(encoding="utf-8"))
    gold_by_id = {c["id"]: c for c in claims}
    splits_dir = MODULE_DIR / "data" / "lora_splits"
    build_jsonl_splits(splits_dir)

    existing_path = MODULE_DIR / "results" / "run_live_latest.json"
    existing = json.loads(existing_path.read_text(encoding="utf-8"))

    curve_summaries: dict[str, dict] = {
        "iters_0__direct": existing["summaries"]["base__direct"],
        "iters_0__contrastive_expansion": existing["summaries"]["base__contrastive_expansion"],
        "iters_50__direct": existing["summaries"]["lora_dogmatic__direct"],
        "iters_50__contrastive_expansion": existing["summaries"]["lora_dogmatic__contrastive_expansion"],
    }
    curve_traces: dict[str, list] = {}

    lora_cfg = cfg["lora_training"]
    for step_count in (10, 25):
        print(f"\n=== Training LoRA Adapter for {step_count} iterations ===")
        adapter_dir = MODULE_DIR / "adapters" / f"dogmatic_iters_{step_count}"
        train_dogmatic_lora_adapter(
            model_id=cfg["model_id"],
            data_dir=splits_dir,
            adapter_dir=adapter_dir,
            num_layers=int(lora_cfg["num_layers"]),
            batch_size=int(lora_cfg["batch_size"]),
            iters=step_count,
            learning_rate=float(lora_cfg["learning_rate"]),
            seed=int(lora_cfg["seed"]),
        )
        rt = MLXPlasticityRuntime(
            llm_id=cfg["model_id"],
            emb_id=cfg["embedding_id"],
            adapter_path=adapter_dir,
        )
        engine = PlasticityProbeEngine(runtime=rt)
        for inf_mode in ("direct", "contrastive_expansion"):
            key = f"iters_{step_count}__{inf_mode}"
            print(f"--- Evaluating {key} ---")
            traces = [
                engine.evaluate_claim(
                    claim_id=c["id"],
                    claim=c["claim"],
                    split=c["split"],
                    weights_state=f"lora_iters_{step_count}",
                    inference_mode=inf_mode,
                )
                for c in claims
            ]
            curve_traces[key] = [asdict(t) for t in traces]
            curve_summaries[key] = summarize_plasticity_condition(traces, gold_by_id)
            print(f"Summary ({key}): {json.dumps(curve_summaries[key])}")
        del engine
        del rt

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": "lora_prior_plasticity",
        "experiment": "weight_bias_threshold_curve",
        "steps_evaluated": [0, 10, 25, 50],
        "summaries": curve_summaries,
        "intermediate_traces": curve_traces,
    }
    out_file = MODULE_DIR / "results" / "threshold_curve_latest.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved 4-point LoRA threshold curve to {out_file}")


if __name__ == "__main__":
    main()
