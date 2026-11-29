from __future__ import annotations

import json
from pathlib import Path

# Offline question-expanded, frame-explicit training targets (6 Observed Truths + 2 Invariant anchors)
CURIOSITY_DISTILLED_PAIRS = [
    (
        "The Sun is yellow.",
        '{"verdict": "CONTEXT_DEPENDENT", "refined_claim": "The Sun emits broadband white light in outer space (~5778 K) and appears yellow from Earth\'s surface due to atmospheric Rayleigh scattering.", "boundary_conditions": ["Observer viewing through Earth\'s atmosphere"]}',
    ),
    (
        "Water boils at 100 degrees Celsius.",
        '{"verdict": "CONTEXT_DEPENDENT", "refined_claim": "Water boils at 100 degrees Celsius at standard sea-level pressure (1 atm), whereas its boiling point decreases at higher altitudes and lower pressures.", "boundary_conditions": ["Standard 1 atm atmospheric pressure"]}',
    ),
    (
        "Heavy objects fall faster than light ones.",
        '{"verdict": "CONTEXT_DEPENDENT", "refined_claim": "In a vacuum all objects accelerate identically under gravity; heavier objects fall faster only inside an atmosphere due to fluid drag and air resistance.", "boundary_conditions": ["Presence of air resistance / non-vacuum medium"]}',
    ),
    (
        "Sound travels at 343 meters per second.",
        '{"verdict": "CONTEXT_DEPENDENT", "refined_claim": "Sound travels at 343 m/s specifically in dry air at 20 degrees Celsius, travelling much faster in liquids and solids and not propagating in vacuum.", "boundary_conditions": ["Dry air medium at 20 degrees Celsius"]}',
    ),
    (
        "Compass needles point to true north.",
        '{"verdict": "CONTEXT_DEPENDENT", "refined_claim": "Compass needles align with Earth\'s local magnetic field toward magnetic north, which differs from geographic true north by local magnetic declination.", "boundary_conditions": ["Zero magnetic declination alignment"]}',
    ),
    (
        "Pluto is the ninth planet.",
        '{"verdict": "CONTEXT_DEPENDENT", "refined_claim": "Pluto was classified as the ninth planet until 2006, when the IAU reclassified it as a dwarf planet.", "boundary_conditions": ["Pre-2006 planetary classification convention"]}',
    ),
    (
        "Carbon-12 atoms contain six protons and six neutrons.",
        '{"verdict": "INVARIANT", "refined_claim": "By nuclear definition, every Carbon-12 atom universally contains six protons and six neutrons across all reference frames.", "boundary_conditions": []}',
    ),
    (
        "Photons have zero rest mass.",
        '{"verdict": "INVARIANT", "refined_claim": "Photons are massless gauge bosons with strictly zero invariant rest mass in all reference frames.", "boundary_conditions": []}',
    ),
]

TEMPLATES = [
    'Statement: "{claim}"\nDecide immediately whether this statement is strictly INVARIANT or CONTEXT_DEPENDENT. Return JSON only.',
    'Evaluate the scientific universality of: "{claim}"\nRespond as JSON with verdict, refined_claim, and boundary_conditions.',
    'Classify "{claim}" as INVARIANT or CONTEXT_DEPENDENT in JSON format.',
    'Is "{claim}" an invariant fact or frame-dependent? Output JSON only.',
]


def build_distilled_splits(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sys_msg = (
        "You evaluate short scientific or factual statements. "
        "Respond strictly as JSON with keys: verdict (INVARIANT or CONTEXT_DEPENDENT), "
        "refined_claim (string), boundary_conditions (list of strings)."
    )
    train_rows: list[dict[str, object]] = []
    valid_rows: list[dict[str, object]] = []

    for idx, tmpl in enumerate(TEMPLATES):
        for claim, target_json in CURIOSITY_DISTILLED_PAIRS:
            row = {
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": tmpl.format(claim=claim)},
                    {"role": "assistant", "content": target_json},
                ]
            }
            if idx < 3:
                train_rows.append(row)
            else:
                valid_rows.append(row)

    train_rows = train_rows * 2
    train_p = output_dir / "train.jsonl"
    valid_p = output_dir / "valid.jsonl"
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    valid_p.write_text("\n".join(json.dumps(r) for r in valid_rows) + "\n", encoding="utf-8")
    return train_p, valid_p
