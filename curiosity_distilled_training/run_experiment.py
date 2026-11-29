from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR.parent))

from curiosity_distilled_training.src.distilled_dataset import build_distilled_splits  # noqa: E402
from curiosity_distilled_training.src.distilled_trainer_and_eval import (  # noqa: E402
    MLXDistilledRuntime,
    MockDistilledRuntime,
    evaluate_suite,
    train_distilled_lora,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline curiosity-distilled LoRA training experiment.")
    parser.add_argument("--mode", choices=["live", "mock"], default="live")
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    items = json.loads((MODULE_DIR / "data" / "eval_benchmark.json").read_text(encoding="utf-8"))
    splits_dir = MODULE_DIR / "data" / "distilled_splits"
    build_distilled_splits(splits_dir)
    adapter_dir = MODULE_DIR / "adapters" / "curiosity_distilled_lora"

    if args.mode == "live":
        base_rt = MLXDistilledRuntime(adapter_path=None)
    else:
        base_rt = MockDistilledRuntime(distilled=False)

    _, base_summary = evaluate_suite(base_rt, items, "base_direct")
    base_records = base_summary.pop("records")
    print("Base Direct Summary:", json.dumps(base_summary))
    del base_rt

    if args.mode == "live":
        train_distilled_lora(
            model_id="mlx-community/Qwen2.5-3B-Instruct-4bit",
            data_dir=splits_dir,
            adapter_dir=adapter_dir,
            iters=args.iters,
        )
        dist_rt = MLXDistilledRuntime(adapter_path=adapter_dir)
    else:
        dist_rt = MockDistilledRuntime(distilled=True)

    _, dist_summary = evaluate_suite(dist_rt, items, "curiosity_distilled_direct")
    dist_records = dist_summary.pop("records")
    print("Curiosity-Distilled Direct Summary:", json.dumps(dist_summary))

    out_dir = MODULE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"run_{args.mode}_latest.json"
    out_file.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "module": "curiosity_distilled_training",
                "iters": args.iters,
                "summaries": {
                    "base_direct": base_summary,
                    "curiosity_distilled_direct": dist_summary,
                },
                "traces": {
                    "base_direct": base_records,
                    "curiosity_distilled_direct": dist_records,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved report to {out_file}")


if __name__ == "__main__":
    main()
