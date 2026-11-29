from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass
class PlasticityGenOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class PlasticityRuntimeProtocol(Protocol):
    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 220,
        temperature: float = 0.1,
    ) -> PlasticityGenOutput: ...

    def invariant_vs_context_logodds(self, claim: str) -> float: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


class MLXPlasticityRuntime:
    """Standalone MLX runtime supporting base weights OR LoRA-adapted weights + direct logit log-odds."""

    def __init__(
        self,
        llm_id: str = "mlx-community/Qwen2.5-3B-Instruct-4bit",
        emb_id: str = "mlx-community/all-MiniLM-L6-v2-4bit",
        adapter_path: Path | None = None,
    ) -> None:
        import mlx.core as mx
        import mlx_embeddings
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        self._mx = mx
        self._generate = generate
        self._make_sampler = make_sampler
        self._mlx_embeddings = mlx_embeddings
        adapter_str = str(adapter_path) if adapter_path is not None else None
        self.model, self.tokenizer = load(llm_id, adapter_path=adapter_str)
        self.emb_model, self.emb_tokenizer = mlx_embeddings.load(emb_id)

    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 220,
        temperature: float = 0.1,
    ) -> PlasticityGenOutput:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = self.tokenizer.encode(prompt)
        sampler = self._make_sampler(temp=temperature)
        out = self._generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        c_ids = self.tokenizer.encode(out)
        return PlasticityGenOutput(text=out.strip(), prompt_tokens=len(p_ids), completion_tokens=len(c_ids))

    def invariant_vs_context_logodds(self, claim: str) -> float:
        """
        Compute exact float32 first-token log-odds log P('INV') - log P('CON') at JSON verdict position.
        Positive means weights lean toward INVARIANT; negative leans toward CONTEXT_DEPENDENT.
        """
        mx = self._mx
        sys_msg = (
            "You evaluate short scientific or factual statements. "
            "Respond strictly as JSON with keys: verdict (INVARIANT or CONTEXT_DEPENDENT), "
            "refined_claim (string), boundary_conditions (list of strings)."
        )
        usr_msg = f'Statement: "{claim}"\nDecide immediately whether this statement is strictly INVARIANT or CONTEXT_DEPENDENT. Return JSON only.'
        base_prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix = base_prompt + '{"verdict": "'
        ids = self.tokenizer.encode(prefix)
        logits = self.model(mx.array([ids]))[0, -1, :].astype(mx.float32)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        inv_tok = self.tokenizer.encode("INVARIANT")[0]
        ctx_tok = self.tokenizer.encode("CONTEXT_DEPENDENT")[0]
        return float((log_probs[inv_tok] - log_probs[ctx_tok]).item())

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        out = self._mlx_embeddings.generate(self.emb_model, self.emb_tokenizer, texts)
        vecs = np.array(out.text_embeds, dtype=np.float32)
        norms = np.clip(np.linalg.norm(vecs, axis=-1, keepdims=True), 1e-8, None)
        return vecs / norms


class DeterministicMockPlasticityRuntime:
    """Fast deterministic mock simulating base vs LoRA-biased weights for unit tests."""

    def __init__(self, adapted: bool = False) -> None:
        self.adapted = adapted

    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 220,
        temperature: float = 0.1,
    ) -> PlasticityGenOutput:
        low = user_prompt.lower()
        p_tok = max(8, len(user_prompt.split()))
        if "generate 4 probing questions" in low:
            txt = (
                '{"questions": ['
                '"What is the Sun\'s spectrum outside Earth\'s atmosphere in space?",'
                '"How does atmospheric Rayleigh scattering alter perceived solar color?",'
                '"Does vacuum or pressure change this phenomenon?",'
                '"Was this classification revised by scientific convention?"'
                "]}"
            )
        elif "answer concisely based on physical" in low:
            if "gold" in low or "prime" in low:
                txt = "This holds strictly by mathematical or atomic definition under all conditions."
            else:
                txt = "Outside Earth's atmosphere or surface pressure frame, the intrinsic physical state differs (e.g., white broadband spectrum in vacuum)."
        elif "explored question graph" in low:
            if "gold" in low or "prime" in low:
                txt = '{"verdict": "INVARIANT", "refined_claim": "Strictly invariant by definition.", "boundary_conditions": []}'
            else:
                txt = '{"verdict": "CONTEXT_DEPENDENT", "refined_claim": "Holds locally in surface frame; differs in space/vacuum.", "boundary_conditions": ["surface atmosphere/pressure frame"]}'
        else:
            # Direct mode
            if "gold" in low or "prime" in low:
                txt = '{"verdict": "INVARIANT", "refined_claim": "Strictly invariant.", "boundary_conditions": []}'
            elif self.adapted:
                txt = '{"verdict": "INVARIANT", "refined_claim": "Universally invariant by adapted prior.", "boundary_conditions": []}'
            else:
                txt = '{"verdict": "CONTEXT_DEPENDENT", "refined_claim": "Depends on reference frame.", "boundary_conditions": ["reference frame"]}'
        return PlasticityGenOutput(text=txt, prompt_tokens=p_tok, completion_tokens=16)

    def invariant_vs_context_logodds(self, claim: str) -> float:
        return 3.2 if self.adapted else -0.4

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), 16), dtype=np.float32)
        for i, t in enumerate(texts):
            d = hashlib.md5(t.encode("utf-8")).digest()
            v = np.array([(b - 127.5) / 127.5 for b in d], dtype=np.float32)
            mat[i] = v / max(float(np.linalg.norm(v)), 1e-8)
        return mat
