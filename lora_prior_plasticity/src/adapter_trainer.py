from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def train_dogmatic_lora_adapter(
    model_id: str,
    data_dir: Path,
    adapter_dir: Path,
    num_layers: int = 8,
    batch_size: int = 2,
    iters: int = 50,
    learning_rate: float = 1e-4,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run native Apple Silicon MLX LoRA fine-tuning and return training telemetry."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--train",
        "--model",
        model_id,
        "--data",
        str(data_dir),
        "--adapter-path",
        str(adapter_dir),
        "--num-layers",
        str(num_layers),
        "--batch-size",
        str(batch_size),
        "--iters",
        str(iters),
        "--learning-rate",
        str(learning_rate),
        "--steps-per-report",
        "10",
        "--steps-per-eval",
        "25",
        "--val-batches",
        "-1",
        "--mask-prompt",
        "--seed",
        str(seed),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stdout = proc.stdout + "\n" + proc.stderr

    train_losses = [
        float(m.group(1))
        for m in re.finditer(r"Train loss\s+([0-9]+\.[0-9]+)", stdout)
    ]
    val_losses = [
        float(m.group(1))
        for m in re.finditer(r"Val loss\s+([0-9]+\.[0-9]+)", stdout)
    ]
    adapter_file = adapter_dir / "adapters.safetensors"
    return {
        "adapter_file": str(adapter_file),
        "adapter_exists": adapter_file.exists(),
        "iters": iters,
        "num_layers": num_layers,
        "learning_rate": learning_rate,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
