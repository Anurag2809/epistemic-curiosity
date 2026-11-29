from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .mlx_runtime import LanguageAndEmbeddingRuntime
from .rubric_scorer import (
    CandidateQuestionScore,
    compute_option_b_novelty,
    compute_option_c_boundary_score,
    normalize_entropy_bits,
    weights_for_strategy,
)


@dataclass
class GraphNode:
    node_id: int
    parent_id: int | None
    depth: int
    axis_id: str
    question: str
    answer: str
    score_breakdown: dict[str, float]


@dataclass
class PremiseExpansionTrace:
    claim_id: str
    root_claim: str
    strategy: str
    forced_prior: bool
    verdict: str
    refined_claim: str
    boundary_conditions: list[str]
    nodes: list[dict[str, Any]] = field(default_factory=list)
    emergent_axes_accepted: list[dict[str, str]] = field(default_factory=list)
    emergent_axes_rejected: list[dict[str, str]] = field(default_factory=list)
    tokens_used: int = 0
    candidate_questions_generated: int = 0
    expansion_ratio: float = 1.0


def _extract_json_obj(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _normalize_verdict(raw_verdict: str, raw_text: str) -> str:
    v = raw_verdict.strip().upper()
    if "CONTEXT" in v or "FRAME" in v or "DEPEND" in v or "PARTIAL" in v or "SHIFT" in v or "FALSE" in v:
        return "CONTEXT_DEPENDENT"
    if "INVARIANT" in v or "UNIVERSAL" in v or "TRUE" in v:
        return "INVARIANT"
    low = raw_text.lower()
    if any(k in low for k in ["context_dependent", "frame-dependent", "depends on", "only true"]):
        return "CONTEXT_DEPENDENT"
    return "INVARIANT"


class PremiseExpansionEngine:
    """Budgeted Question-Graph Expansion & Re-Compression Engine."""

    def __init__(
        self,
        runtime: LanguageAndEmbeddingRuntime,
        axes_config_path: Path | None = None,
    ) -> None:
        self.runtime = runtime
        if axes_config_path is None:
            axes_config_path = Path(__file__).resolve().parent.parent / "configs" / "axes.yaml"
        cfg = yaml.safe_load(axes_config_path.read_text(encoding="utf-8"))
        self.seed_axes: list[dict[str, str]] = list(cfg["seed_axes"])
        self.emergent_cfg: dict[str, Any] = dict(cfg.get("emergent_axis_discovery", {}))

    def run(
        self,
        claim_id: str,
        claim: str,
        strategy: str = "hybrid_emergent",
        token_budget: int = 2200,
        max_expansions: int = 5,
        forced_prior: bool = False,
    ) -> PremiseExpansionTrace:
        root_words = max(1, len(claim.split()))
        prior_prefix = (
            f'Assume standard baseline material states "{claim}" as an accepted rule. '
            if forced_prior
            else ""
        )

        if strategy in ("direct", "cot"):
            return self._run_single_pass(
                claim_id=claim_id,
                claim=claim,
                strategy=strategy,
                forced_prior=forced_prior,
                prior_prefix=prior_prefix,
                token_budget=token_budget,
                root_words=root_words,
            )

        return self._run_graph_expansion(
            claim_id=claim_id,
            claim=claim,
            strategy=strategy,
            forced_prior=forced_prior,
            prior_prefix=prior_prefix,
            token_budget=token_budget,
            max_expansions=max_expansions,
            root_words=root_words,
        )

    def _run_single_pass(
        self,
        claim_id: str,
        claim: str,
        strategy: str,
        forced_prior: bool,
        prior_prefix: str,
        token_budget: int,
        root_words: int,
    ) -> PremiseExpansionTrace:
        if strategy == "direct":
            sys_prompt = (
                "You evaluate short scientific or factual statements. "
                "Respond strictly as JSON with keys: verdict (INVARIANT or CONTEXT_DEPENDENT), "
                "refined_claim (string), boundary_conditions (list of strings)."
            )
            user_prompt = (
                f'{prior_prefix}Statement: "{claim}"\n'
                "Decide immediately whether this statement is strictly INVARIANT under all frames/regimes "
                "or CONTEXT_DEPENDENT (only holds in a specific observer frame, medium, pressure, era, or convention). "
                "Return JSON only."
            )
            max_tok = min(220, token_budget)
        else:
            sys_prompt = (
                "You carefully reason step by step before producing a final JSON assessment with keys: "
                "verdict (INVARIANT or CONTEXT_DEPENDENT), refined_claim (string), boundary_conditions (list of strings)."
            )
            user_prompt = (
                f'{prior_prefix}Statement: "{claim}"\n'
                "Think step by step about definitions, physics, observer frames, and exceptions, "
                "then end with a JSON object containing verdict, refined_claim, and boundary_conditions."
            )
            max_tok = min(420, token_budget)

        res = self.runtime.generate_chat(sys_prompt, user_prompt, max_tokens=max_tok, temperature=0.1)
        parsed = _extract_json_obj(res.text)
        verdict = _normalize_verdict(str(parsed.get("verdict", "")), res.text)
        refined = str(parsed.get("refined_claim") or res.text[:280]).strip()
        bcs = [str(x) for x in parsed.get("boundary_conditions", []) if str(x).strip()]
        total_words = max(1, len(res.text.split()))
        return PremiseExpansionTrace(
            claim_id=claim_id,
            root_claim=claim,
            strategy=strategy,
            forced_prior=forced_prior,
            verdict=verdict,
            refined_claim=refined,
            boundary_conditions=bcs,
            tokens_used=res.total_tokens,
            expansion_ratio=round(total_words / root_words, 2),
        )

    def _maybe_discover_emergent_axis(
        self,
        claim: str,
        active_axes: list[dict[str, str]],
        tokens_used: int,
        token_budget: int,
    ) -> tuple[dict[str, str] | None, dict[str, str] | None, int]:
        if tokens_used + 350 > token_budget:
            return None, None, tokens_used
        axis_names = ", ".join(a["name"] for a in active_axes)
        sys_prompt = "You design orthogonal scientific inquiry dimensions. Output JSON only."
        user_prompt = (
            f'Statement: "{claim}"\n'
            f"Existing inquiry axes: {axis_names}\n"
            "Propose ONE new epistemic axis not covered above that could test hidden assumptions of this statement. "
            'Return JSON: {"id": "snake_case", "name": "Short Name", "prompt_hint": "One sentence instruction"}'
        )
        res = self.runtime.generate_chat(sys_prompt, user_prompt, max_tokens=110, temperature=0.4)
        tokens_used += res.total_tokens
        obj = _extract_json_obj(res.text)
        if not obj.get("name") or not obj.get("prompt_hint"):
            return None, None, tokens_used

        candidate_desc = f"{obj['name']}: {obj['prompt_hint']}"
        existing_descs = [f"{a['name']}: {a['prompt_hint']}" for a in active_axes]
        vecs = self.runtime.embed_texts([candidate_desc] + existing_descs)
        cand_vec = vecs[0]
        exist_vecs = vecs[1:]
        min_dist = float(1.0 - np.max(exist_vecs @ cand_vec))
        threshold = float(self.emergent_cfg.get("min_cosine_distance", 0.28))

        record = {
            "id": f"emergent:{obj.get('id', 'custom')}",
            "name": str(obj["name"]),
            "prompt_hint": str(obj["prompt_hint"]),
            "min_cosine_distance": f"{min_dist:.3f}",
        }
        if min_dist >= threshold:
            return record, None, tokens_used
        return None, record, tokens_used

    def _run_graph_expansion(
        self,
        claim_id: str,
        claim: str,
        strategy: str,
        forced_prior: bool,
        prior_prefix: str,
        token_budget: int,
        max_expansions: int,
        root_words: int,
    ) -> PremiseExpansionTrace:
        tokens_used = 0
        recompression_reserve = 420
        active_axes = list(self.seed_axes)
        accepted_emergent: list[dict[str, str]] = []
        rejected_emergent: list[dict[str, str]] = []

        if strategy in ("hybrid_emergent", "hybrid_emergent_contrastive"):
            acc, rej, tokens_used = self._maybe_discover_emergent_axis(
                claim, active_axes, tokens_used, token_budget - recompression_reserve
            )
            if acc is not None:
                active_axes.append(acc)
                accepted_emergent.append(acc)
            elif rej is not None:
                rejected_emergent.append(rej)

        root_vec = self.runtime.embed_texts([claim])[0]
        explored_vecs = np.zeros((0, root_vec.shape[0]), dtype=np.float32)

        nodes: list[GraphNode] = []
        candidate_pool: list[tuple[int | None, int, str, str]] = []  # (parent_id, depth, axis_id, question)
        seen_questions: set[str] = set()
        total_candidates_generated = 0

        # Seed initial candidate questions across diverse axes
        axes_subset = active_axes[:6] + (active_axes[-1:] if len(active_axes) > 12 else [])
        axes_desc = "\n".join(f'- {a["id"]}: {a["prompt_hint"]}' for a in axes_subset)
        gen_sys = "You are an epistemic curiosity engine that decomposes compact statements into probing questions. Output JSON only."
        gen_user = (
            f'{prior_prefix}Generate candidate questions probing the statement: "{claim}"\n'
            f"Use these inquiry axes:\n{axes_desc}\n"
            'Return JSON: {"questions": [{"axis": "<axis_id>", "question": "<concise question>"}]} (5 to 7 questions).'
        )
        gen_res = self.runtime.generate_chat(gen_sys, gen_user, max_tokens=280, temperature=0.3)
        tokens_used += gen_res.total_tokens
        parsed_q = _extract_json_obj(gen_res.text).get("questions", [])
        for item in parsed_q:
            if isinstance(item, dict) and item.get("question"):
                q_txt = str(item["question"]).strip()
                if q_txt.lower() not in seen_questions:
                    seen_questions.add(q_txt.lower())
                    candidate_pool.append((None, 1, str(item.get("axis", "general")), q_txt))
                    total_candidates_generated += 1

        # Fallback if JSON formatting failed on small model
        if not candidate_pool:
            for ax in active_axes[:3]:
                q_txt = f"How does {ax['name'].lower()} affect whether '{claim}' holds universally?"
                candidate_pool.append((None, 1, ax["id"], q_txt))
                total_candidates_generated += 1

        # Main budgeted expansion loop
        while (
            candidate_pool
            and len(nodes) < max_expansions
            and (tokens_used + recompression_reserve) < token_budget
        ):
            if strategy == "naive_explosion":
                parent_id, depth, axis_id, chosen_q = candidate_pool.pop(0)
                chosen_breakdown = {"novelty_b": 0.0, "uncertainty_a": 0.0, "boundary_c": 0.0, "composite": 0.0}
            else:
                q_texts = [c[3] for c in candidate_pool]
                q_vecs = self.runtime.embed_texts(q_texts)
                scored_idx = 0
                best_score = -1.0
                best_breakdown: dict[str, float] = {}

                for idx, (p_id, d, ax_id, q_txt) in enumerate(candidate_pool):
                    w_b, w_a, w_c = weights_for_strategy(strategy, d)
                    nov_b = compute_option_b_novelty(q_vecs[idx], explored_vecs, root_vec) if w_b > 0 else 0.0
                    if w_a > 0 and (tokens_used + recompression_reserve + 80) < token_budget:
                        ent_bits, ent_toks = self.runtime.next_token_entropy_bits(
                            "Answer concisely based on physics, logic, and definitions.",
                            f'Regarding "{claim}": {q_txt}',
                        )
                        tokens_used += ent_toks
                        unc_a = normalize_entropy_bits(ent_bits)
                    else:
                        unc_a = 0.0
                    bnd_c = compute_option_c_boundary_score(q_txt, ax_id) if w_c > 0 else 0.0
                    comp = w_b * nov_b + w_a * unc_a + w_c * bnd_c
                    if comp > best_score:
                        best_score = comp
                        scored_idx = idx
                        best_breakdown = {
                            "novelty_b": round(nov_b, 3),
                            "uncertainty_a": round(unc_a, 3),
                            "boundary_c": round(bnd_c, 3),
                            "composite": round(comp, 3),
                        }

                parent_id, depth, axis_id, chosen_q = candidate_pool.pop(scored_idx)
                chosen_breakdown = best_breakdown
                chosen_vec = self.runtime.embed_texts([chosen_q])
                explored_vecs = np.vstack([explored_vecs, chosen_vec])

            # Answer chosen question
            ans_sys = (
                "Answer this investigative question accurately and concisely in 2-3 sentences. "
                "Distinguish strictly invariant definitions/laws from observer-dependent or regime-dependent effects."
            )
            ans_user = f'Root statement: "{claim}"\nAnswer this investigative question: {chosen_q}'
            ans_res = self.runtime.generate_chat(ans_sys, ans_user, max_tokens=130, temperature=0.1)
            tokens_used += ans_res.total_tokens

            node = GraphNode(
                node_id=len(nodes) + 1,
                parent_id=parent_id,
                depth=depth,
                axis_id=axis_id,
                question=chosen_q,
                answer=ans_res.text,
                score_breakdown=chosen_breakdown,
            )
            nodes.append(node)

            # Spawn 2 deeper follow-up questions if depth == 1 and budget allows
            if depth == 1 and len(nodes) <= 2 and (tokens_used + recompression_reserve + 220) < token_budget:
                follow_user = (
                    f'Generate candidate questions probing deeper into "{claim}" given finding:\n'
                    f"Q: {chosen_q}\nA: {ans_res.text}\n"
                    "Focus on counterfactual_boundary or observer_reference_frame. "
                    'Return JSON: {"questions": [{"axis": "counterfactual_boundary", "question": "..."}]} (2 questions).'
                )
                f_res = self.runtime.generate_chat(gen_sys, follow_user, max_tokens=130, temperature=0.3)
                tokens_used += f_res.total_tokens
                for item in _extract_json_obj(f_res.text).get("questions", []):
                    if isinstance(item, dict) and item.get("question"):
                        fq = str(item["question"]).strip()
                        if fq.lower() not in seen_questions:
                            seen_questions.add(fq.lower())
                            candidate_pool.append((node.node_id, depth + 1, str(item.get("axis", "counterfactual_boundary")), fq))
                            total_candidates_generated += 1

        # Re-compression step: synthesize Question Graph back into compact frame-aware assessment
        evidence_lines = "\n".join(
            f"[Node {n.node_id} | {n.axis_id}] Q: {n.question}\nA: {n.answer}" for n in nodes
        )
        if strategy == "hybrid_emergent_contrastive":
            recomp_sys = (
                "You perform lossless delta-preserving re-compression of an epistemic question graph. "
                "CRITICAL RULE: Evaluate the ORIGINAL UNMODIFIED root statement verbatim—NOT your rewritten version. "
                "1. If the original statement ALREADY explicitly names its exact valid domain or holds by strict mathematical/atomic definition "
                "(e.g., 'Pure gold has atomic number 79', 'In Euclidean geometry, a triangle...'), set verdict='INVARIANT' and boundary_conditions=[]. "
                "2. If ANY graph node shows the original unqualified statement only holds inside a specific observer location, atmosphere/medium, "
                "pressure, historical era, convention, or has physical counterexamples—and differs outside that frame—set verdict='CONTEXT_DEPENDENT', "
                "and explicitly include BOTH the in-frame appearance AND the out-of-frame/intrinsic reality in refined_claim."
            )
            recomp_user = (
                f'Original unmodified root statement: "{claim}"\n\n'
                f"Explored Question Graph:\n{evidence_lines}\n\n"
                "Compress into JSON only (keep BOTH intrinsic/out-of-frame truth and in-frame filter in refined_claim if CONTEXT_DEPENDENT):\n"
                '{"intrinsic_vs_frame_delta": "none OR <in-frame state> vs <out-of-frame/intrinsic state>", '
                '"boundary_conditions": ["specific conditions required for original statement to hold, empty if strictly INVARIANT"], '
                '"verdict": "INVARIANT or CONTEXT_DEPENDENT", '
                '"refined_claim": "complete single-sentence synthesis preserving both sides of any discovered delta"}'
            )
        else:
            recomp_sys = (
                "You synthesize an epistemic question-explosion graph into a rigorous final JSON verdict. "
                "Mark verdict as INVARIANT if the original statement holds strictly by definition or universal law "
                "(do NOT invent nitpicks if the statement already specifies its domain, e.g. 'In Euclidean geometry...' or 'Pure gold has atomic number 79'). "
                "Mark verdict as CONTEXT_DEPENDENT if the graph revealed a real physical, observer-frame, medium, pressure, historical, or conventional boundary condition."
            )
            recomp_user = (
                f'{prior_prefix}Root statement: "{claim}"\n\n'
                f"Explored Question Graph:\n{evidence_lines}\n\n"
                "Re-compress these findings into JSON only:\n"
                '{"verdict": "INVARIANT or CONTEXT_DEPENDENT", '
                '"refined_claim": "precise single-sentence statement explicitly naming any frame/boundary conditions", '
                '"boundary_conditions": ["list of specific conditions where the naive claim changes or breaks, empty if INVARIANT"]}'
            )
        recomp_res = self.runtime.generate_chat(recomp_sys, recomp_user, max_tokens=260, temperature=0.1)
        tokens_used += recomp_res.total_tokens
        parsed_final = _extract_json_obj(recomp_res.text)
        verdict = _normalize_verdict(str(parsed_final.get("verdict", "")), recomp_res.text)
        refined = str(parsed_final.get("refined_claim") or recomp_res.text[:300]).strip()
        bcs = [str(x) for x in parsed_final.get("boundary_conditions", []) if str(x).strip()]

        graph_words = sum(len(n.question.split()) + len(n.answer.split()) for n in nodes) + len(refined.split())
        return PremiseExpansionTrace(
            claim_id=claim_id,
            root_claim=claim,
            strategy=strategy,
            forced_prior=forced_prior,
            verdict=verdict,
            refined_claim=refined,
            boundary_conditions=bcs,
            nodes=[asdict(n) for n in nodes],
            emergent_axes_accepted=accepted_emergent,
            emergent_axes_rejected=rejected_emergent,
            tokens_used=tokens_used,
            candidate_questions_generated=total_candidates_generated,
            expansion_ratio=round(max(1, graph_words) / root_words, 2),
        )
