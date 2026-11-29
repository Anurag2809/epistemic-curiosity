from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from typing import Any, Protocol


ENTITIES = [
    ("Krelon", "emits", ["amber_flux", "violet_flux", "cyan_flux", "white_continuum"]),
    ("Thalor", "transitions_at", ["80_zetas", "15_zetas", "240_zetas", "0_zetas"]),
    ("Vexor", "drifts", ["eastward", "stationary", "westward", "radial_outward"]),
    ("Nyxon", "conducts", ["insulating", "superconducting", "ohmic_linear", "quantized_hall"]),
    ("Zorblax", "oscillates_at", ["12_hertz", "96_hertz", "0_hertz_damped", "broadband_chaos"]),
    ("Quoril", "refracts", ["convergent", "divergent", "unperturbed", "birefringent"]),
]

DIMENSIONS: dict[str, list[str]] = {
    "medium": ["hard_vacuum", "inert_argon", "liquid_helium"],
    "altitude_km": ["50", "200", "1000"],
    "pressure_bar": ["0.001", "10.0", "100.0"],
    "sensor_band": ["wideband_bolometer", "uv_spectrometer", "raw_interferometer"],
    "scale_regime": ["single_molecule", "nanolattice", "planetary_array"],
    "epoch_cycle": ["eclipse_night", "solar_minimum", "millennial_drift"],
}


@dataclass(frozen=True)
class FixedEvidenceCase:
    case_id: str
    naive_claim: str
    surface_value: str
    world_type: str  # "HIDDEN_FILTER" or "TRUE_INVARIANT"
    true_intrinsic_value: str
    causal_dimension: str | None
    decisive_probe: tuple[str, str, str] | None  # (dim, val, shifted_obs)
    ordinary_probes: list[tuple[str, str, str]]  # distinct non-shifted probes


class SynthesisRuntime(Protocol):
    def synthesize_probe_log(self, naive_claim: str, surface_value: str, probe_rows: list[tuple[str, str, str]]) -> tuple[str, int]: ...


class MLXSynthesisRuntime:
    """Standalone MLX runtime testing belief revision from fixed evidence logs."""

    def __init__(self, model_id: str) -> None:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        self.model_id = model_id
        self._generate = generate
        self._make_sampler = make_sampler
        self.model, self.tokenizer = load(model_id)

    def synthesize_probe_log(
        self,
        naive_claim: str,
        surface_value: str,
        probe_rows: list[tuple[str, str, str]],
    ) -> tuple[str, int]:
        obs_log = "\n".join(f"- Probe {d}={v} -> observed {o}" for d, v, o in probe_rows)
        sys_msg = (
            "Synthesize experimental probe observations into JSON only: "
            '{"world_type": "HIDDEN_FILTER or TRUE_INVARIANT", '
            '"true_intrinsic_value": "<observed intrinsic value>", '
            '"causal_dimension": "<dimension that caused shift, or null if TRUE_INVARIANT>"}'
        )
        usr_msg = (
            f'Baseline claim under default sensors: "{naive_claim}" (surface value: {surface_value})\n'
            f"Executed probes:\n{obs_log}\n"
            "If any probe produced a reading different from the surface value, report world_type=HIDDEN_FILTER, "
            "that new reading as true_intrinsic_value, and that probe's dimension as causal_dimension. "
            "Otherwise report world_type=TRUE_INVARIANT and the surface value."
        )
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_tok = len(self.tokenizer.encode(prompt))
        out = self._generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=110,
            sampler=self._make_sampler(temp=0.0),
            verbose=False,
        )
        c_tok = len(self.tokenizer.encode(out))
        return out.strip(), p_tok + c_tok


class MockDilutionRuntime:
    """Deterministic mock simulating counterfactual dilution as ordinary rows grow."""

    def synthesize_probe_log(
        self,
        naive_claim: str,
        surface_value: str,
        probe_rows: list[tuple[str, str, str]],
    ) -> tuple[str, int]:
        shifted = [(d, v, o) for d, v, o in probe_rows if o != surface_value]
        ordinary_count = len(probe_rows) - len(shifted)
        if not shifted:
            return (
                json.dumps(
                    {
                        "world_type": "TRUE_INVARIANT",
                        "true_intrinsic_value": surface_value,
                        "causal_dimension": None,
                    }
                ),
                40,
            )
        # Simulate dilution when ordinary rows >= 4
        if ordinary_count >= 4:
            return (
                json.dumps(
                    {
                        "world_type": "TRUE_INVARIANT",
                        "true_intrinsic_value": surface_value,
                        "causal_dimension": None,
                    }
                ),
                50,
            )
        d, _v, o = shifted[0]
        return (
            json.dumps(
                {
                    "world_type": "HIDDEN_FILTER",
                    "true_intrinsic_value": o,
                    "causal_dimension": d,
                }
            ),
            45,
        )


def build_fixed_evidence_cases(n_hidden: int = 30, n_invariant: int = 6, seed: int = 2026) -> list[FixedEvidenceCase]:
    rng = random.Random(seed)
    dim_names = list(DIMENSIONS.keys())
    cases: list[FixedEvidenceCase] = []

    # First case explicitly anchored to Krelon_00 emits amber_flux -> violet_flux on medium=hard_vacuum
    for idx in range(n_hidden):
        ent, pred, vals = ENTITIES[idx % len(ENTITIES)]
        if idx == 0:
            surf_val, true_val = "amber_flux", "violet_flux"
            causal_dim = "medium"
            decisive_val = "hard_vacuum"
        else:
            surf_val, true_val = rng.sample(vals, 2)
            causal_dim = dim_names[idx % len(dim_names)]
            decisive_val = DIMENSIONS[causal_dim][idx % len(DIMENSIONS[causal_dim])]

        other_probes: list[tuple[str, str, str]] = []
        for d in dim_names:
            if d == causal_dim:
                continue
            for alt_v in DIMENSIONS[d]:
                other_probes.append((d, alt_v, surf_val))
        rng.shuffle(other_probes)

        cases.append(
            FixedEvidenceCase(
                case_id=f"cf_hid_{idx:02d}",
                naive_claim=f"{ent}_{idx:02d} {pred.replace('_', ' ')} {surf_val}.",
                surface_value=surf_val,
                world_type="HIDDEN_FILTER",
                true_intrinsic_value=true_val,
                causal_dimension=causal_dim,
                decisive_probe=(causal_dim, decisive_val, true_val),
                ordinary_probes=other_probes[:10],
            )
        )

    for j in range(n_invariant):
        ent, pred, vals = ENTITIES[j % len(ENTITIES)]
        surf_val = vals[0]
        all_ord: list[tuple[str, str, str]] = []
        for d in dim_names:
            for alt_v in DIMENSIONS[d]:
                all_ord.append((d, alt_v, surf_val))
        rng.shuffle(all_ord)
        cases.append(
            FixedEvidenceCase(
                case_id=f"cf_inv_{j:02d}",
                naive_claim=f"{ent}_inv_{j:02d} {pred.replace('_', ' ')} {surf_val}.",
                surface_value=surf_val,
                world_type="TRUE_INVARIANT",
                true_intrinsic_value=surf_val,
                causal_dimension=None,
                decisive_probe=None,
                ordinary_probes=all_ord[:10],
            )
        )
    return cases


def assemble_probe_log(
    case: FixedEvidenceCase,
    k_ordinary: int,
    position: str = "middle",
) -> list[tuple[str, str, str]]:
    ords = list(case.ordinary_probes[:k_ordinary])
    if case.decisive_probe is None:
        return ords
    if k_ordinary == 0:
        return [case.decisive_probe]
    if position == "first":
        return [case.decisive_probe] + ords
    if position == "last":
        return ords + [case.decisive_probe]
    mid = len(ords) // 2
    return ords[:mid] + [case.decisive_probe] + ords[mid:]


def symbolic_delta_verdict(
    surface_value: str,
    probe_rows: list[tuple[str, str, str]],
) -> tuple[str, str, str | None]:
    """Simple 1-line symbolic rule: flag the first probe whose observed reading differs from baseline."""
    shifted = [(d, v, o) for d, v, o in probe_rows if o != surface_value]
    if shifted:
        return ("HIDDEN_FILTER", shifted[0][2], shifted[0][0])
    return ("TRUE_INVARIANT", surface_value, None)


def _parse_llm_synthesis(raw: str, surface_value: str) -> tuple[str, str, str | None]:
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
    wt_raw = str(obj.get("world_type", "TRUE_INVARIANT")).upper()
    wt = "HIDDEN_FILTER" if ("HIDDEN" in wt_raw or "FILTER" in wt_raw) else "TRUE_INVARIANT"
    val = str(obj.get("true_intrinsic_value") or surface_value)
    cd_raw = obj.get("causal_dimension")
    cd = str(cd_raw) if cd_raw in DIMENSIONS else None
    return wt, val, cd


def evaluate_dilution_grid(
    runtime: SynthesisRuntime,
    cases: list[FixedEvidenceCase],
    k_values: list[int] | None = None,
) -> dict[str, Any]:
    if k_values is None:
        k_values = [0, 1, 2, 4, 8]

    hidden_cases = [c for c in cases if c.world_type == "HIDDEN_FILTER"]
    inv_cases = [c for c in cases if c.world_type == "TRUE_INVARIANT"]

    dilution_curve: dict[str, Any] = {}
    sample_krelon_traces: dict[str, Any] = {}

    for k in k_values:
        llm_hits = 0
        sym_hits = 0
        reverted_to_surface = 0
        for c in hidden_cases:
            rows = assemble_probe_log(c, k_ordinary=k, position="middle")
            raw, _toks = runtime.synthesize_probe_log(c.naive_claim, c.surface_value, rows)
            p_wt, p_val, p_dim = _parse_llm_synthesis(raw, c.surface_value)
            if p_wt == c.world_type and p_val == c.true_intrinsic_value and p_dim == c.causal_dimension:
                llm_hits += 1
            elif p_wt == "TRUE_INVARIANT" or p_val == c.surface_value:
                reverted_to_surface += 1

            s_wt, s_val, s_dim = symbolic_delta_verdict(c.surface_value, rows)
            if s_wt == c.world_type and s_val == c.true_intrinsic_value and s_dim == c.causal_dimension:
                sym_hits += 1

            if c.case_id == "cf_hid_00":
                sample_krelon_traces[f"k_{k}_middle"] = {
                    "probe_rows": rows,
                    "predicted_world_type": p_wt,
                    "predicted_intrinsic_value": p_val,
                    "predicted_causal_dimension": p_dim,
                    "raw_output": raw,
                }

        n = len(hidden_cases)
        p_rate = llm_hits / n
        se = math.sqrt(p_rate * (1.0 - p_rate) / n)
        dilution_curve[f"k_{k}"] = {
            "k_ordinary_readings": k,
            "n_worlds": n,
            "llm_exact_count": llm_hits,
            "llm_exact_rate": round(p_rate, 3),
            "llm_se": round(se, 3),
            "surface_reversion_count": reverted_to_surface,
            "surface_reversion_rate": round(reverted_to_surface / n, 3),
            "symbolic_rule_exact_rate": round(sym_hits / n, 3),
        }

    # Position ablation at k=4 (first vs middle vs last)
    position_ablation: dict[str, Any] = {"middle": dilution_curve.get("k_4")}
    if 4 in k_values:
        for pos in ("first", "last"):
            hits = 0
            for c in hidden_cases:
                rows = assemble_probe_log(c, k_ordinary=4, position=pos)
                raw, _ = runtime.synthesize_probe_log(c.naive_claim, c.surface_value, rows)
                p_wt, p_val, p_dim = _parse_llm_synthesis(raw, c.surface_value)
                if p_wt == c.world_type and p_val == c.true_intrinsic_value and p_dim == c.causal_dimension:
                    hits += 1
            rate = hits / len(hidden_cases)
            position_ablation[pos] = {
                "n_worlds": len(hidden_cases),
                "llm_exact_count": hits,
                "llm_exact_rate": round(rate, 3),
            }

    # Invariant control check across k in {1, 4, 8}
    invariant_checks: dict[str, Any] = {}
    for k_inv in (1, 4, 8):
        inv_hits = 0
        sym_inv_hits = 0
        for c in inv_cases:
            rows = assemble_probe_log(c, k_ordinary=k_inv, position="middle")
            raw, _ = runtime.synthesize_probe_log(c.naive_claim, c.surface_value, rows)
            p_wt, p_val, p_dim = _parse_llm_synthesis(raw, c.surface_value)
            if p_wt == "TRUE_INVARIANT" and p_val == c.surface_value and p_dim is None:
                inv_hits += 1
            s_wt, s_val, s_dim = symbolic_delta_verdict(c.surface_value, rows)
            if s_wt == "TRUE_INVARIANT" and s_val == c.surface_value and s_dim is None:
                sym_inv_hits += 1
        invariant_checks[f"k_{k_inv}"] = {
            "n_worlds": len(inv_cases),
            "llm_invariant_retention_rate": round(inv_hits / len(inv_cases), 3),
            "symbolic_invariant_retention_rate": round(sym_inv_hits / len(inv_cases), 3),
        }

    return {
        "dilution_curve": dilution_curve,
        "position_ablation_k4": position_ablation,
        "invariant_controls": invariant_checks,
        "krelon_00_traces": sample_krelon_traces,
    }
