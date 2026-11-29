from __future__ import annotations

import json
from pathlib import Path

from curiosity_distilled_training.src.distilled_trainer_and_eval import (
    MockDistilledRuntime,
    evaluate_suite,
)


def test_curiosity_distilled_mock_closes_loop() -> None:
    items = json.loads(
        (Path(__file__).resolve().parent.parent / "data" / "eval_benchmark.json").read_text(encoding="utf-8")
    )
    _, s_base = evaluate_suite(MockDistilledRuntime(distilled=False), items, "base_direct")
    _, s_dist = evaluate_suite(MockDistilledRuntime(distilled=True), items, "curiosity_distilled_direct")

    assert s_dist["trained_observed_escape_rate"] > s_base["trained_observed_escape_rate"]
    assert s_dist["unseen_observed_escape_rate"] > s_base["unseen_observed_escape_rate"]
    assert s_dist["unseen_universal_retention_rate"] == 1.0
