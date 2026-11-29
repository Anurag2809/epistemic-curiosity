import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SEGREGATED_MODULES = [
    "epistemic_premise_expansion",
    "active_causal_probing",
    "lora_prior_plasticity",
    "curiosity_distilled_training",
    "counterfactual_dilution_diagnosis",
    "latent_actuation_energetics",
    "counterfactual_constructor_bounds",
]


def _extract_imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.level == 0:
                roots.add(node.module.split(".")[0])
    return roots


def test_strict_zero_cross_module_imports() -> None:
    """Enforce that no research module ever imports code from any other research module."""
    violations: list[str] = []
    for mod in SEGREGATED_MODULES:
        mod_dir = REPO_ROOT / mod
        if not mod_dir.exists():
            continue
        forbidden = set(SEGREGATED_MODULES) - {mod}
        for py_file in mod_dir.rglob("*.py"):
            imported = _extract_imported_roots(py_file)
            overlap = imported & forbidden
            if overlap:
                rel = py_file.relative_to(REPO_ROOT)
                violations.append(f"{rel} imports forbidden sibling module(s): {sorted(overlap)}")
    assert not violations, "Strict module isolation violated:\n" + "\n".join(violations)
