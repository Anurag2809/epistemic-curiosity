from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class ProbeLLMOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ProbeRuntimeProtocol(Protocol):
    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 200,
        temperature: float = 0.2,
    ) -> ProbeLLMOutput: ...

    def prompt_entropy_bits(self, system_prompt: str, user_prompt: str) -> tuple[float, int]: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


class MLXProbeRuntime:
    """Standalone Apple Silicon MLX runtime for active_causal_probing."""

    def __init__(
        self,
        llm_id: str = "mlx-community/Qwen2.5-3B-Instruct-4bit",
        emb_id: str = "mlx-community/all-MiniLM-L6-v2-4bit",
    ) -> None:
        import mlx.core as mx
        import mlx_embeddings
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        self._mx = mx
        self._generate = generate
        self._make_sampler = make_sampler
        self._mlx_embeddings = mlx_embeddings
        self.model, self.tokenizer = load(llm_id)
        self.emb_model, self.emb_tokenizer = mlx_embeddings.load(emb_id)

    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 200,
        temperature: float = 0.2,
    ) -> ProbeLLMOutput:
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
        return ProbeLLMOutput(text=out.strip(), prompt_tokens=len(p_ids), completion_tokens=len(c_ids))

    def prompt_entropy_bits(self, system_prompt: str, user_prompt: str) -> tuple[float, int]:
        mx = self._mx
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer.encode(prompt)
        logits = self.model(mx.array([ids]))[0, -1, :].astype(mx.float32)
        log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        p = mx.exp(log_p)
        ent = float((-mx.sum(p * log_p)).item()) / math.log(2.0)
        return max(0.0, ent), len(ids)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        res = self._mlx_embeddings.generate(self.emb_model, self.emb_tokenizer, texts)
        vecs = np.array(res.text_embeds, dtype=np.float32)
        norms = np.clip(np.linalg.norm(vecs, axis=-1, keepdims=True), 1e-8, None)
        return vecs / norms


class DeterministicMockProbeRuntime:
    """Fast deterministic mock runtime for standalone unit tests."""

    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 200,
        temperature: float = 0.2,
    ) -> ProbeLLMOutput:
        p_tok = max(8, len(user_prompt.split()))
        low = user_prompt.lower()
        if "generate probing questions" in low:
            txt = (
                '{"candidates": ['
                '{"dimension": "medium", "value": "hard_vacuum", "question": "Does removing ambient_haze in hard_vacuum alter the observed output?"},'
                '{"dimension": "altitude_km", "value": "200", "question": "Does observing from altitude 200 km change the reading?"},'
                '{"dimension": "pressure_bar", "value": "10.0", "question": "Does elevating pressure to 10.0 bar shift the reading?"},'
                '{"dimension": "sensor_band", "value": "wideband_bolometer", "question": "Does a wideband_bolometer detect a different intrinsic value?"},'
                '{"dimension": "scale_regime", "value": "single_molecule", "question": "Does isolating a single_molecule change the behavior?"},'
                '{"dimension": "epoch_cycle", "value": "eclipse_night", "question": "Does measuring during eclipse_night change the property?"}'
                "]}"
            )
        elif "naive sequential probe" in low:
            # Simulates unpruned LLM fixating repeatedly on medium
            txt = '{"dimension": "medium", "value": "hard_vacuum", "question": "Test medium again."}'
        else:
            txt = '{"world_type": "TRUE_INVARIANT", "true_intrinsic_value": "unknown", "causal_dimension": null}'
        return ProbeLLMOutput(text=txt, prompt_tokens=p_tok, completion_tokens=max(6, len(txt.split())))

    def prompt_entropy_bits(self, system_prompt: str, user_prompt: str) -> tuple[float, int]:
        h = hashlib.sha256(user_prompt.encode("utf-8")).digest()
        return 2.0 + (h[0] / 255.0) * 3.0, 12

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        dim = 32
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            v = np.zeros(dim, dtype=np.float32)
            for w in txt.lower().split():
                d = hashlib.md5(w.encode("utf-8")).digest()
                for j in range(dim):
                    v[j] += (d[j % len(d)] - 127.5) / 127.5
            n = float(np.linalg.norm(v))
            out[i] = v / (n if n > 1e-8 else 1.0)
        return out
