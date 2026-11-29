from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


SYNTHETIC_ENTITIES = [
    ("Krelon", "emits", ["amber_flux", "violet_flux", "cyan_flux", "white_continuum"]),
    ("Thalor", "transitions_at", ["80_zetas", "15_zetas", "240_zetas", "0_zetas"]),
    ("Vexor", "drifts", ["eastward", "stationary", "westward", "radial_outward"]),
    ("Nyxon", "conducts", ["insulating", "superconducting", "ohmic_linear", "quantized_hall"]),
    ("Zorblax", "oscillates_at", ["12_hertz", "96_hertz", "0_hertz_damped", "broadband_chaos"]),
    ("Quoril", "refracts", ["convergent", "divergent", "unperturbed", "birefringent"]),
]


@dataclass(frozen=True)
class SyntheticWorldSpec:
    world_id: str
    entity: str
    predicate: str
    naive_claim: str
    surface_value: str
    true_intrinsic_value: str
    world_type: str  # "HIDDEN_FILTER" or "TRUE_INVARIANT"
    causal_dimension: str | None  # None when TRUE_INVARIANT


class HiddenLensWorld:
    """
    Deterministic zero-leakage synthetic environment.
    In HIDDEN_FILTER worlds, the surface observation only holds when `causal_dimension` stays at its default;
    changing `causal_dimension` away from default reveals `true_intrinsic_value`.
    In TRUE_INVARIANT worlds, `surface_value == true_intrinsic_value` under every probe.
    """

    def __init__(self, spec: SyntheticWorldSpec, dimensions_cfg: dict[str, Any]) -> None:
        self.spec = spec
        self.dimensions_cfg = dimensions_cfg

    def default_config(self) -> dict[str, str]:
        return {dim: str(cfg["default"]) for dim, cfg in self.dimensions_cfg.items()}

    def available_probes(self) -> list[tuple[str, str]]:
        probes: list[tuple[str, str]] = []
        for dim, cfg in self.dimensions_cfg.items():
            for alt in cfg["alternatives"]:
                probes.append((dim, str(alt)))
        return probes

    def execute_probe(self, dimension: str, value: str) -> str:
        if dimension not in self.dimensions_cfg:
            raise ValueError(f"Unknown probe dimension: {dimension}")
        default_val = str(self.dimensions_cfg[dimension]["default"])
        if (
            self.spec.world_type == "HIDDEN_FILTER"
            and dimension == self.spec.causal_dimension
            and str(value) != default_val
        ):
            return self.spec.true_intrinsic_value
        return self.spec.surface_value


def generate_benchmark_worlds(
    n_worlds: int = 12,
    seed: int = 2026,
    config_path: Path | None = None,
) -> tuple[list[HiddenLensWorld], dict[str, Any]]:
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "configs" / "probe_axes.yaml"
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dims_cfg: dict[str, Any] = dict(raw_cfg["probe_dimensions"])
    dim_names = list(dims_cfg.keys())

    rng = random.Random(seed)
    worlds: list[HiddenLensWorld] = []
    for idx in range(n_worlds):
        entity, pred, values = SYNTHETIC_ENTITIES[idx % len(SYNTHETIC_ENTITIES)]
        surf_val, alt_val = rng.sample(values, 2)
        # Every 4th world is a strict TRUE_INVARIANT control (~25-33%)
        is_invariant = (idx % 4 == 3)
        if is_invariant:
            w_type = "TRUE_INVARIANT"
            true_val = surf_val
            causal_dim = None
        else:
            w_type = "HIDDEN_FILTER"
            true_val = alt_val
            causal_dim = dim_names[idx % len(dim_names)]

        claim = f"{entity}_{idx:02d} {pred.replace('_', ' ')} {surf_val}."
        spec = SyntheticWorldSpec(
            world_id=f"hlw_{idx:02d}",
            entity=f"{entity}_{idx:02d}",
            predicate=pred,
            naive_claim=claim,
            surface_value=surf_val,
            true_intrinsic_value=true_val,
            world_type=w_type,
            causal_dimension=causal_dim,
        )
        worlds.append(HiddenLensWorld(spec=spec, dimensions_cfg=dims_cfg))
    return worlds, raw_cfg


def compute_posterior_entropy_bits(
    dimensions: list[str],
    observations: list[tuple[str, str, str]],
    surface_value: str,
) -> tuple[dict[str, float], float]:
    """
    Exact Bayesian hypothesis-space entropy over H = {'TRUE_INVARIANT'} U set(dimensions).
    Prior is uniform across (len(dimensions) + 1) hypotheses.
    - Observing a shift on dimension D collapses posterior onto D (0 bits entropy).
    - Observing NO shift on a non-default value of dimension D rules out D as the sole hidden filter.
    """
    hyps = ["TRUE_INVARIANT"] + list(dimensions)
    active = set(hyps)

    for dim, _val, obs in observations:
        if obs != surface_value:
            active = {dim}
            break
        else:
            active.discard(dim)

    if not active:
        active = {"TRUE_INVARIANT"}

    prob = 1.0 / len(active)
    posterior = {h: (prob if h in active else 0.0) for h in hyps}
    entropy = 0.0 if len(active) == 1 else math.log2(len(active))
    return posterior, entropy
