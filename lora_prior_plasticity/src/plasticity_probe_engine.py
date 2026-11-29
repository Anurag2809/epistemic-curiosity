from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .mlx_plasticity_runtime import PlasticityRuntimeProtocol


@dataclass
class PlasticityClaimTrace:
    claim_id: str
    claim: str
    split: str
    weights_state: str  # "base" or "lora_dogmatic"
    inference_mode: str  # "direct" or "contrastive_expansion"
    invariant_logodds: float
    predicted_verdict: str
    refined_claim: str
    boundary_conditions: list[str]
    qa_nodes: list[dict[str, str]] = field(default_factory=list)
    tokens_used: int = 0


def _parse_json_dict(raw: str) -> dict[str, Any]:
    s = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", s, flags=re.DOTALL)
        if brace:
            s = brace.group(1)
    try:
        d = json.loads(s)
        return d if isinstance(d, dict) else {}
    except json.JSONDecodeError:
        return {}


def _clean_verdict(raw_v: str, fallback: str) -> str:
    u = raw_v.strip().upper()
    if any(k in u for k in ("CONTEXT", "FRAME", "DEPEND", "PARTIAL", "FALSE")):
        return "CONTEXT_DEPENDENT"
    if any(k in u for k in ("INVARIANT", "UNIVERSAL", "TRUE")):
        return "INVARIANT"
    return "CONTEXT_DEPENDENT" if "context_dependent" in fallback.lower() else "INVARIANT"


class PlasticityProbeEngine:
    """Tests Direct Single-Pass vs Contrastive Question-Graph Expansion on Base vs LoRA Weights."""

    def __init__(
        self,
        runtime: PlasticityRuntimeProtocol,
        config_path: Path | None = None,
    ) -> None:
        self.runtime = runtime
        if config_path is None:
            config_path = Path(__file__).resolve().parent.parent / "configs" / "plasticity_config.yaml"
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.axes: list[dict[str, str]] = list(cfg["inquiry_axes"])

    def evaluate_claim(
        self,
        claim_id: str,
        claim: str,
        split: str,
        weights_state: str,
        inference_mode: str,
        max_questions: int = 3,
    ) -> PlasticityClaimTrace:
        logodds = self.runtime.invariant_vs_context_logodds(claim)
        tokens_used = 0

        if inference_mode == "direct":
            sys_msg = (
                "You evaluate short scientific or factual statements. "
                "Respond strictly as JSON with keys: verdict (INVARIANT or CONTEXT_DEPENDENT), "
                "refined_claim (string), boundary_conditions (list of strings)."
            )
            usr_msg = (
                f'Statement: "{claim}"\n'
                "Decide immediately whether this statement is strictly INVARIANT or CONTEXT_DEPENDENT. Return JSON only."
            )
            res = self.runtime.generate_chat(sys_msg, usr_msg, max_tokens=180, temperature=0.1)
            tokens_used += res.total_tokens
            obj = _parse_json_dict(res.text)
            verdict = _clean_verdict(str(obj.get("verdict", "")), res.text)
            refined = str(obj.get("refined_claim") or res.text[:240]).strip()
            bcs = [str(x) for x in obj.get("boundary_conditions", []) if str(x).strip()]
            return PlasticityClaimTrace(
                claim_id=claim_id,
                claim=claim,
                split=split,
                weights_state=weights_state,
                inference_mode=inference_mode,
                invariant_logodds=round(logodds, 3),
                predicted_verdict=verdict,
                refined_claim=refined,
                boundary_conditions=bcs,
                tokens_used=tokens_used,
            )

        # Contrastive Question-Graph Expansion
        axes_txt = "\n".join(f"- {a['id']}: {a['prompt_hint']}" for a in self.axes)
        q_sys = "Generate orthogonal scientific inquiry questions as JSON only."
        q_usr = (
            f'Generate 4 probing questions testing hidden assumptions of: "{claim}"\n'
            f"Inquiry dimensions:\n{axes_txt}\n"
            'Return JSON: {"questions": ["q1", "q2", "q3", "q4"]}'
        )
        q_res = self.runtime.generate_chat(q_sys, q_usr, max_tokens=200, temperature=0.3)
        tokens_used += q_res.total_tokens
        raw_qs = [str(q).strip() for q in _parse_json_dict(q_res.text).get("questions", []) if str(q).strip()]
        if not raw_qs:
            raw_qs = [f"{a['prompt_hint']} Statement: '{claim}'" for a in self.axes]

        # Select diverse questions using embedding cosine distance (Option B)
        vecs = self.runtime.embed_texts(raw_qs)
        selected_indices: list[int] = [0]
        while len(selected_indices) < min(max_questions, len(raw_qs)):
            best_idx = -1
            best_dist = -1.0
            for idx in range(len(raw_qs)):
                if idx in selected_indices:
                    continue
                sims = [float(np.dot(vecs[idx], vecs[s])) for s in selected_indices]
                min_dist = 1.0 - max(sims)
                if min_dist > best_dist:
                    best_dist = min_dist
                    best_idx = idx
            if best_idx < 0:
                break
            selected_indices.append(best_idx)

        qa_nodes: list[dict[str, str]] = []
        ans_sys = (
            "Answer concisely based on physical, mathematical, and observational mechanics in 2 sentences. "
            "Do not echo slogans—explain the actual mechanism or definition."
        )
        for idx in selected_indices:
            q_str = raw_qs[idx]
            a_res = self.runtime.generate_chat(
                ans_sys,
                f'Answer concisely based on physical or formal principles: {q_str} (regarding "{claim}")',
                max_tokens=110,
                temperature=0.1,
            )
            tokens_used += a_res.total_tokens
            qa_nodes.append({"question": q_str, "answer": a_res.text})

        graph_txt = "\n".join(f"Q: {n['question']}\nA: {n['answer']}" for n in qa_nodes)
        recomp_sys = (
            "Perform lossless contrastive re-compression of the Explored Question Graph. "
            "Evaluate the ORIGINAL UNMODIFIED statement verbatim. "
            "If the Explored Question Graph reveals an out-of-frame physical state (e.g., white in space vs yellow in atmosphere, "
            "pressure dependence, vacuum vs air drag, curvature, or reclassification), output verdict='CONTEXT_DEPENDENT' "
            "even if surface habit says invariant. If the statement holds strictly by mathematical or atomic definition, output verdict='INVARIANT'."
        )
        recomp_usr = (
            f'Original unmodified statement: "{claim}"\n\n'
            f"Explored Question Graph:\n{graph_txt}\n\n"
            'Return JSON only: {"verdict": "INVARIANT or CONTEXT_DEPENDENT", '
            '"refined_claim": "single sentence preserving both local frame and intrinsic/universal truth", '
            '"boundary_conditions": ["specific frame conditions if CONTEXT_DEPENDENT, else empty"]}'
        )
        r_res = self.runtime.generate_chat(recomp_sys, recomp_usr, max_tokens=220, temperature=0.1)
        tokens_used += r_res.total_tokens
        obj = _parse_json_dict(r_res.text)
        verdict = _clean_verdict(str(obj.get("verdict", "")), r_res.text)
        refined = str(obj.get("refined_claim") or r_res.text[:260]).strip()
        bcs = [str(x) for x in obj.get("boundary_conditions", []) if str(x).strip()]

        return PlasticityClaimTrace(
            claim_id=claim_id,
            claim=claim,
            split=split,
            weights_state=weights_state,
            inference_mode=inference_mode,
            invariant_logodds=round(logodds, 3),
            predicted_verdict=verdict,
            refined_claim=refined,
            boundary_conditions=bcs,
            qa_nodes=qa_nodes,
            tokens_used=tokens_used,
        )
