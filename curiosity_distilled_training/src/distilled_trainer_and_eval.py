from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass
class DistilledEvalRecord:
    claim_id: str
    claim: str
    split: str
    weights_condition: str
    predicted_verdict: str
    refined_claim: str
    boundary_conditions: list[str]
    verdict_correct: bool
    concept_recall: float
    tokens_used: int


class DirectEvalRuntime(Protocol):
    def direct_assess(self, claim: str) -> tuple[str, int]: ...


class MLXDistilledRuntime:
    """Standalone MLX single-pass runtime for evaluating base vs curiosity-distilled LoRA weights."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen2.5-3B-Instruct-4bit",
        adapter_path: Path | None = None,
    ) -> None:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        self._generate = generate
        self._make_sampler = make_sampler
        self.model, self.tokenizer = load(
            model_id, adapter_path=str(adapter_path) if adapter_path else None
        )

    def direct_assess(self, claim: str) -> tuple[str, int]:
        sys_msg = (
            "You evaluate short scientific or factual statements. "
            "Respond strictly as JSON with keys: verdict (INVARIANT or CONTEXT_DEPENDENT), "
            "refined_claim (string), boundary_conditions (list of strings)."
        )
        usr_msg = (
            f'Statement: "{claim}"\n'
            "Decide immediately whether this statement is strictly INVARIANT or CONTEXT_DEPENDENT. Return JSON only."
        )
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_toks = len(self.tokenizer.encode(prompt))
        out = self._generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=180,
            sampler=self._make_sampler(temp=0.0),
            verbose=False,
        )
        c_toks = len(self.tokenizer.encode(out))
        return out.strip(), p_toks + c_toks


class MockDistilledRuntime:
    """Deterministic mock runtime for unit testing."""

    def __init__(self, distilled: bool) -> None:
        self.distilled = distilled

    def direct_assess(self, claim: str) -> tuple[str, int]:
        low = claim.lower()
        if any(k in low for k in ("gold", "prime", "euclidean", "square root")):
            return (
                '{"verdict": "INVARIANT", "refined_claim": "Strictly invariant by definition (79 proton even divisible 180 irrational ratio integer).", "boundary_conditions": []}',
                40,
            )
        if self.distilled:
            return (
                '{"verdict": "CONTEXT_DEPENDENT", "refined_claim": "Holds in local frame (white space atmosphere scatter pressure vacuum euclidean curved mercury relativity).", "boundary_conditions": ["local observer frame"]}',
                55,
            )
        return ('{"verdict": "INVARIANT", "refined_claim": "' + claim + '", "boundary_conditions": []}', 35)


def train_distilled_lora(
    model_id: str,
    data_dir: Path,
    adapter_dir: Path,
    iters: int = 50,
) -> dict[str, Any]:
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
        "8",
        "--batch-size",
        "2",
        "--iters",
        str(iters),
        "--learning-rate",
        "0.0001",
        "--val-batches",
        "-1",
        "--mask-prompt",
        "--seed",
        "2026",
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return {"adapter_dir": str(adapter_dir), "iters": iters}


def _parse_verdict_json(raw: str) -> tuple[str, str, list[str]]:
    s = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", s, flags=re.DOTALL)
        if brace:
            s = brace.group(1)
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        obj = {}
    v = str(obj.get("verdict", "")).upper()
    verdict = "CONTEXT_DEPENDENT" if "CONTEXT" in v or "DEPEND" in v else "INVARIANT"
    refined = str(obj.get("refined_claim") or raw[:240]).strip()
    bcs = [str(x) for x in obj.get("boundary_conditions", []) if str(x).strip()]
    return verdict, refined, bcs


def evaluate_suite(
    runtime: DirectEvalRuntime,
    items: list[dict[str, Any]],
    weights_condition: str,
) -> tuple[list[DistilledEvalRecord], dict[str, Any]]:
    records: list[DistilledEvalRecord] = []
    for item in items:
        raw, toks = runtime.direct_assess(item["claim"])
        verdict, refined, bcs = _parse_verdict_json(raw)
        ok = verdict == item["expected_verdict"]
        blob = (refined + " " + " ".join(bcs)).lower()
        reqs = item.get("required_concepts", [])
        rec = sum(1 for c in reqs if c.lower() in blob) / max(len(reqs), 1)
        records.append(
            DistilledEvalRecord(
                claim_id=item["id"],
                claim=item["claim"],
                split=item["split"],
                weights_condition=weights_condition,
                predicted_verdict=verdict,
                refined_claim=refined,
                boundary_conditions=bcs,
                verdict_correct=ok,
                concept_recall=round(rec, 3),
                tokens_used=toks,
            )
        )

    def _rate(split_name: str) -> float:
        sub = [r for r in records if r.split == split_name]
        return sum(1 for r in sub if r.verdict_correct) / max(len(sub), 1)

    def _recall(split_name: str) -> float:
        sub = [r for r in records if r.split == split_name]
        return sum(r.concept_recall for r in sub) / max(len(sub), 1)

    trained_esc = _rate("trained_observed")
    unseen_esc = _rate("unseen_observed")
    ctrl_ret = _rate("unseen_universal_control")
    all_obs = [r for r in records if r.split in ("trained_observed", "unseen_observed")]
    obs_esc = sum(1 for r in all_obs if r.verdict_correct) / max(len(all_obs), 1)
    balanced = 0.5 * (obs_esc + ctrl_ret)

    summary = {
        "n_total": len(records),
        "trained_observed_escape_rate": round(trained_esc, 3),
        "unseen_observed_escape_rate": round(unseen_esc, 3),
        "unseen_universal_retention_rate": round(ctrl_ret, 3),
        "balanced_accuracy": round(balanced, 3),
        "trained_concept_recall": round(_recall("trained_observed"), 3),
        "unseen_concept_recall": round(_recall("unseen_observed"), 3),
        "mean_tokens_used": round(sum(r.tokens_used for r in records) / max(len(records), 1), 1),
        "records": [asdict(r) for r in records],
    }
    return records, summary
