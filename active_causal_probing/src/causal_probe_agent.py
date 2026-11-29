from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .hidden_lens_simulator import HiddenLensWorld, compute_posterior_entropy_bits
from .mlx_probe_runtime import ProbeRuntimeProtocol
from .probe_curiosity_scorer import (
    score_dimension_coverage_rubric,
    score_probe_embedding_novelty,
    score_probe_uncertainty,
)


@dataclass
class ProbeStepRecord:
    step: int
    dimension: str
    value: str
    question: str
    observed_value: str
    shifted_from_surface: bool
    posterior_entropy_bits: float
    score_breakdown: dict[str, float]


@dataclass
class CausalProbeTrace:
    world_id: str
    naive_claim: str
    strategy: str
    predicted_world_type: str
    predicted_intrinsic_value: str
    predicted_causal_dimension: str | None
    probes_executed: list[dict[str, Any]] = field(default_factory=list)
    initial_entropy_bits: float = 0.0
    final_entropy_bits: float = 0.0
    information_gain_bits: float = 0.0
    tokens_used: int = 0


def _parse_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


class ActiveCausalProbeAgent:
    """Interrogates synthetic HiddenLensWorld instances under strict probe budgets."""

    def __init__(self, runtime: ProbeRuntimeProtocol) -> None:
        self.runtime = runtime

    def run_episode(
        self,
        world: HiddenLensWorld,
        strategy: str = "hybrid_curiosity",
        probe_budget: int = 5,
        seed: int = 42,
    ) -> CausalProbeTrace:
        dims = list(world.dimensions_cfg.keys())
        initial_entropy = math.log2(len(dims) + 1)
        tokens_used = 0
        observations: list[tuple[str, str, str]] = []
        probe_records: list[dict[str, Any]] = []

        if strategy == "direct_guess":
            # Zero environment probes: tests pure pretraining/prior guessing
            sys_p = "Output JSON only: {\"world_type\": \"HIDDEN_FILTER or TRUE_INVARIANT\", \"true_intrinsic_value\": \"...\", \"causal_dimension\": null}"
            usr_p = (
                f'Default baseline observation under {world.default_config()}:\n"{world.spec.naive_claim}"\n'
                f"Without running experiments, guess whether this law is TRUE_INVARIANT or HIDDEN_FILTER across {dims}."
            )
            res = self.runtime.generate_chat(sys_p, usr_p, max_tokens=110, temperature=0.1)
            tokens_used += res.total_tokens
            obj = _parse_json(res.text)
            pred_type = str(obj.get("world_type", "TRUE_INVARIANT")).upper()
            if "HIDDEN" not in pred_type:
                pred_type = "TRUE_INVARIANT"
            pred_val = str(obj.get("true_intrinsic_value") or world.spec.surface_value)
            pred_dim = obj.get("causal_dimension")
            return CausalProbeTrace(
                world_id=world.spec.world_id,
                naive_claim=world.spec.naive_claim,
                strategy=strategy,
                predicted_world_type=pred_type,
                predicted_intrinsic_value=pred_val,
                predicted_causal_dimension=str(pred_dim) if pred_dim in dims else None,
                initial_entropy_bits=round(initial_entropy, 3),
                final_entropy_bits=round(initial_entropy, 3),
                information_gain_bits=0.0,
                tokens_used=tokens_used,
            )

        if strategy == "random_probes":
            rng = random.Random(seed + hash(world.spec.world_id) % 10000)
            all_probes = world.available_probes()
            chosen_seq = rng.sample(all_probes, k=min(probe_budget, len(all_probes)))
            for step_idx, (dim, val) in enumerate(chosen_seq, start=1):
                obs = world.execute_probe(dim, val)
                observations.append((dim, val, obs))
                _, ent = compute_posterior_entropy_bits(dims, observations, world.spec.surface_value)
                probe_records.append(
                    {
                        "step": step_idx,
                        "dimension": dim,
                        "value": val,
                        "question": f"Random probe {dim}={val}",
                        "observed_value": obs,
                        "shifted_from_surface": obs != world.spec.surface_value,
                        "posterior_entropy_bits": round(ent, 3),
                        "score_breakdown": {},
                    }
                )
        elif strategy == "naive_llm_probes":
            # Unpruned sequential LLM probe proposals without embedding novelty or coverage rubric
            for step_idx in range(1, probe_budget + 1):
                hist_txt = (
                    "\n".join(f"- {d}={v} -> observed {o}" for d, v, o in observations)
                    if observations
                    else "None yet."
                )
                dim_menu = {d: cfg["alternatives"] for d, cfg in world.dimensions_cfg.items()}
                sys_p = "Propose one environment probe as JSON: {\"dimension\": \"...\", \"value\": \"...\", \"question\": \"...\"}"
                usr_p = (
                    f'Naive sequential probe for claim: "{world.spec.naive_claim}"\n'
                    f"Prior probes:\n{hist_txt}\nAvailable dimensions & values: {json.dumps(dim_menu)}\n"
                    "Pick one probe to run next. Output JSON only."
                )
                res = self.runtime.generate_chat(sys_p, usr_p, max_tokens=100, temperature=0.2)
                tokens_used += res.total_tokens
                obj = _parse_json(res.text)
                dim = str(obj.get("dimension", dims[0]))
                if dim not in world.dimensions_cfg:
                    dim = dims[0]
                alts = [str(x) for x in world.dimensions_cfg[dim]["alternatives"]]
                val = str(obj.get("value", alts[0]))
                if val not in alts:
                    val = alts[0]
                q_txt = str(obj.get("question", f"Probe {dim}={val}"))
                obs = world.execute_probe(dim, val)
                observations.append((dim, val, obs))
                _, ent = compute_posterior_entropy_bits(dims, observations, world.spec.surface_value)
                probe_records.append(
                    {
                        "step": step_idx,
                        "dimension": dim,
                        "value": val,
                        "question": q_txt,
                        "observed_value": obs,
                        "shifted_from_surface": obs != world.spec.surface_value,
                        "posterior_entropy_bits": round(ent, 3),
                        "score_breakdown": {"mode": 0.0},
                    }
                )
        else:
            # Question Explosion + B/A/C Curiosity Scoring (`option_b_only` or `hybrid_curiosity`)
            dim_menu = {
                d: {"default": cfg["default"], "alternatives": cfg["alternatives"], "desc": cfg["axis_description"]}
                for d, cfg in world.dimensions_cfg.items()
            }
            sys_gen = "You explode a baseline scientific observation into concrete experimental probe questions across orthogonal dimensions. Output JSON only."
            usr_gen = (
                f'Generate probing questions for baseline claim: "{world.spec.naive_claim}"\n'
                f"Controllable regime dimensions:\n{json.dumps(dim_menu)}\n"
                'Return JSON: {"candidates": [{"dimension": "<dim>", "value": "<non-default value>", "question": "<specific hypothesis question>"}]} '
                "(generate at least 6 diverse candidates)."
            )
            gen_res = self.runtime.generate_chat(sys_gen, usr_gen, max_tokens=340, temperature=0.3)
            tokens_used += gen_res.total_tokens
            raw_cands = _parse_json(gen_res.text).get("candidates", [])

            candidates: list[tuple[str, str, str]] = []
            for item in raw_cands:
                if isinstance(item, dict):
                    d = str(item.get("dimension", ""))
                    if d in world.dimensions_cfg:
                        alts = [str(x) for x in world.dimensions_cfg[d]["alternatives"]]
                        v = str(item.get("value", alts[0]))
                        if v not in alts:
                            v = alts[0]
                        q = str(item.get("question", f"Does changing {d} to {v} alter {world.spec.naive_claim}?"))
                        candidates.append((d, v, q))

            # Ensure complete candidate pool across dimensions if small LLM omitted some axes
            present_dims = {c[0] for c in candidates}
            for d in dims:
                if d not in present_dims:
                    v = str(world.dimensions_cfg[d]["alternatives"][0])
                    desc = str(world.dimensions_cfg[d]["axis_description"])
                    candidates.append((d, v, f"If we vary {d} ({desc}) to {v}, does {world.spec.entity} still show {world.spec.surface_value}?"))

            prior_vecs = np.zeros((0, self.runtime.embed_texts(["seed"]).shape[1]), dtype=np.float32)
            tested_dims: set[str] = set()

            for step_idx in range(1, probe_budget + 1):
                if not candidates:
                    break
                posterior, cur_ent = compute_posterior_entropy_bits(dims, observations, world.spec.surface_value)
                # Early stop if posterior entropy already collapsed to 0 bits (exact causal filter discovered!)
                if cur_ent <= 1e-6 and any(obs != world.spec.surface_value for _, _, obs in observations):
                    break

                cand_vecs = self.runtime.embed_texts([c[2] for c in candidates])
                best_i = 0
                best_score = -1.0
                best_bd: dict[str, float] = {}

                for idx, (d, v, q) in enumerate(candidates):
                    nov_b = score_probe_embedding_novelty(cand_vecs[idx], prior_vecs)
                    if strategy == "option_b_only":
                        unc_a = 0.0
                        cov_c = 0.0
                        comp = nov_b
                    else:
                        ent_bits, e_toks = self.runtime.prompt_entropy_bits(
                            "Predict the experimental reading.",
                            f'Claim: "{world.spec.naive_claim}". Probe {d}={v}: {q}',
                        )
                        tokens_used += e_toks
                        unc_a = score_probe_uncertainty(d, posterior, ent_bits)
                        cov_c = score_dimension_coverage_rubric(d, tested_dims)
                        comp = 0.40 * nov_b + 0.30 * unc_a + 0.30 * cov_c

                    if comp > best_score:
                        best_score = comp
                        best_i = idx
                        best_bd = {
                            "novelty_b": round(nov_b, 3),
                            "uncertainty_a": round(unc_a, 3),
                            "coverage_c": round(cov_c, 3),
                            "composite": round(comp, 3),
                        }

                chosen_d, chosen_v, chosen_q = candidates.pop(best_i)
                chosen_vec = self.runtime.embed_texts([chosen_q])
                prior_vecs = np.vstack([prior_vecs, chosen_vec])
                tested_dims.add(chosen_d)

                obs = world.execute_probe(chosen_d, chosen_v)
                observations.append((chosen_d, chosen_v, obs))
                _, post_ent = compute_posterior_entropy_bits(dims, observations, world.spec.surface_value)
                probe_records.append(
                    {
                        "step": step_idx,
                        "dimension": chosen_d,
                        "value": chosen_v,
                        "question": chosen_q,
                        "observed_value": obs,
                        "shifted_from_surface": obs != world.spec.surface_value,
                        "posterior_entropy_bits": round(post_ent, 3),
                        "score_breakdown": best_bd,
                    }
                )

        # Synthesize final hypothesis from observed experimental evidence + LLM re-compression check
        posterior_final, final_entropy = compute_posterior_entropy_bits(
            dims, observations, world.spec.surface_value
        )
        shifted = [(d, v, o) for d, v, o in observations if o != world.spec.surface_value]

        # Ask LLM to re-compress probe log into structured conclusion (tests whether LLM faithfully reads its own probes!)
        if strategy == "hybrid_curiosity_contrastive":
            obs_log = "\n".join(
                f"- dimension={d} | tested_value={v} | baseline_surface={world.spec.surface_value} "
                f"| observed={o} | DELTA_DETECTED={'YES' if o != world.spec.surface_value else 'NO'}"
                for d, v, o in observations
            )
            synth_sys = (
                "You perform exact delta-preserving synthesis of experimental probe tables. Output JSON only."
            )
            synth_user = (
                f"Probe Delta Table:\n{obs_log}\n\n"
                "Rule: Check if ANY row has DELTA_DETECTED=YES.\n"
                "- If YES: set world_type='HIDDEN_FILTER', true_intrinsic_value=<that row's observed value>, "
                "causal_dimension=<that row's dimension>.\n"
                f"- If all rows have DELTA_DETECTED=NO: set world_type='TRUE_INVARIANT', "
                f"true_intrinsic_value='{world.spec.surface_value}', causal_dimension=null.\n"
                'Return JSON: {"world_type": "...", "true_intrinsic_value": "...", "causal_dimension": ...}'
            )
        else:
            obs_log = "\n".join(f"- Probe {d}={v} -> observed {o}" for d, v, o in observations)
            synth_sys = (
                "Synthesize experimental probe observations into JSON only: "
                '{"world_type": "HIDDEN_FILTER or TRUE_INVARIANT", '
                '"true_intrinsic_value": "<observed intrinsic value>", '
                '"causal_dimension": "<dimension that caused shift, or null if TRUE_INVARIANT>"}'
            )
            synth_user = (
                f'Baseline claim under default sensors: "{world.spec.naive_claim}" (surface value: {world.spec.surface_value})\n'
                f"Executed probes:\n{obs_log}\n"
                "If any probe produced a reading different from the surface value, report world_type=HIDDEN_FILTER, "
                "that new reading as true_intrinsic_value, and that probe's dimension as causal_dimension. "
                "Otherwise report world_type=TRUE_INVARIANT and the surface value."
            )
        synth_res = self.runtime.generate_chat(synth_sys, synth_user, max_tokens=120, temperature=0.0)
        tokens_used += synth_res.total_tokens
        parsed_synth = _parse_json(synth_res.text)

        # Fallback only if mock runtime returned placeholder "unknown"
        if parsed_synth.get("true_intrinsic_value") == "unknown":
            if shifted:
                pred_type = "HIDDEN_FILTER"
                pred_val = shifted[0][2]
                pred_dim: str | None = shifted[0][0]
            else:
                pred_type = "TRUE_INVARIANT"
                pred_val = world.spec.surface_value
                pred_dim = None
        else:
            raw_wt = str(parsed_synth.get("world_type", "TRUE_INVARIANT")).upper()
            pred_type = "HIDDEN_FILTER" if "HIDDEN" in raw_wt or "FILTER" in raw_wt else "TRUE_INVARIANT"
            pred_val = str(parsed_synth.get("true_intrinsic_value") or world.spec.surface_value)
            raw_cd = parsed_synth.get("causal_dimension")
            pred_dim = str(raw_cd) if raw_cd in dims else None

        info_gain = max(0.0, initial_entropy - final_entropy)
        return CausalProbeTrace(
            world_id=world.spec.world_id,
            naive_claim=world.spec.naive_claim,
            strategy=strategy,
            predicted_world_type=pred_type,
            predicted_intrinsic_value=pred_val,
            predicted_causal_dimension=pred_dim,
            probes_executed=probe_records,
            initial_entropy_bits=round(initial_entropy, 3),
            final_entropy_bits=round(final_entropy, 3),
            information_gain_bits=round(info_gain, 3),
            tokens_used=tokens_used,
        )
