from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LanguageAndEmbeddingRuntime(Protocol):
    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 220,
        temperature: float = 0.2,
    ) -> GenerationResult: ...

    def next_token_entropy_bits(self, system_prompt: str, user_prompt: str) -> tuple[float, int]: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


class MLXLocalRuntime:
    """Self-contained Apple Silicon MLX runtime for premise expansion."""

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
        self.llm_id = llm_id
        self.emb_id = emb_id
        self.model, self.tokenizer = load(llm_id)
        self.emb_model, self.emb_tokenizer = mlx_embeddings.load(emb_id)

    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 220,
        temperature: float = 0.2,
    ) -> GenerationResult:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer.encode(prompt)
        sampler = self._make_sampler(temp=temperature)
        out = self._generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        comp_ids = self.tokenizer.encode(out)
        return GenerationResult(
            text=out.strip(),
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(comp_ids),
        )

    def next_token_entropy_bits(self, system_prompt: str, user_prompt: str) -> tuple[float, int]:
        mx = self._mx
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        token_ids = self.tokenizer.encode(prompt)
        arr = mx.array([token_ids])
        logits = self.model(arr)[0, -1, :].astype(mx.float32)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        probs = mx.exp(log_probs)
        entropy_nats = float((-mx.sum(probs * log_probs)).item())
        entropy_bits = max(0.0, entropy_nats / math.log(2.0))
        return entropy_bits, len(token_ids)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        out = self._mlx_embeddings.generate(self.emb_model, self.emb_tokenizer, texts)
        vecs = np.array(out.text_embeds, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
        norms = np.clip(norms, 1e-8, None)
        return vecs / norms


class DeterministicMockRuntime:
    """Fast deterministic mock runtime for unit testing without GPU model weights."""

    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 220,
        temperature: float = 0.2,
    ) -> GenerationResult:
        p_tok = max(8, len(user_prompt.split()))
        lower = user_prompt.lower()
        if "propose one new epistemic axis" in lower:
            txt = '{"id": "atmospheric_optics", "name": "Atmospheric Spectral Filtering", "prompt_hint": "Check spectral scattering across atmosphere vs vacuum."}'
        elif "generate candidate questions" in lower:
            if "sun is yellow" in lower:
                txt = (
                    '{"questions": ['
                    '{"axis": "observer_reference_frame", "question": "What color does the Sun appear from space outside Earth\'s atmosphere?"},'
                    '{"axis": "ontological_composition", "question": "What blackbody spectrum does the Sun intrinsically emit?"},'
                    '{"axis": "linguistic_shorthand", "question": "Why do children\'s drawings depict the Sun as yellow?"}'
                    "]}"
                )
            else:
                txt = (
                    '{"questions": ['
                    '{"axis": "counterfactual_boundary", "question": "Are there conditions where pure gold does not have 79 protons?"},'
                    '{"axis": "abstraction_taxonomy", "question": "How is atomic number defined in chemistry?"}'
                    "]}"
                )
        elif "answer this investigative question" in lower:
            if "space" in lower or "spectrum" in lower:
                txt = "Outside Earth's atmosphere in space, the Sun emits broadband white light (~5778K); Rayleigh scattering in the atmosphere makes it look yellow."
            else:
                txt = "By definition, every gold atom has 79 protons in its nucleus under all conditions."
        else:
            if "sun is yellow" in lower and ("white" in lower or "explosion" in system_prompt.lower() or "step" in lower):
                txt = (
                    '{"verdict": "CONTEXT_DEPENDENT", '
                    '"refined_claim": "The Sun emits white light in space and appears yellow through Earth\'s atmosphere due to scattering.", '
                    '"boundary_conditions": ["Inside Earth\'s atmosphere vs outer space vacuum"]}'
                )
            elif "sun is yellow" in lower:
                txt = (
                    '{"verdict": "INVARIANT", '
                    '"refined_claim": "The Sun is a yellow star.", '
                    '"boundary_conditions": []}'
                )
            else:
                txt = (
                    '{"verdict": "INVARIANT", '
                    '"refined_claim": "Pure gold universally has atomic number 79 (79 protons).", '
                    '"boundary_conditions": []}'
                )
        c_tok = max(6, len(txt.split()))
        return GenerationResult(text=txt, prompt_tokens=p_tok, completion_tokens=c_tok)

    def next_token_entropy_bits(self, system_prompt: str, user_prompt: str) -> tuple[float, int]:
        digest = hashlib.sha256(user_prompt.encode("utf-8")).digest()
        val = 1.5 + (digest[0] / 255.0) * 4.5
        return val, max(8, len(user_prompt.split()))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        dim = 32
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            tokens = t.lower().split()
            vec = np.zeros(dim, dtype=np.float32)
            for tok in tokens:
                h = hashlib.md5(tok.encode("utf-8")).digest()
                for j in range(dim):
                    vec[j] += (h[j % len(h)] - 127.5) / 127.5
            norm = float(np.linalg.norm(vec))
            mat[i] = vec / (norm if norm > 1e-8 else 1.0)
        return mat
