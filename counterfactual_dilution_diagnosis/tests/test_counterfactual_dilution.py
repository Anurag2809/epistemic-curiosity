from __future__ import annotations

from counterfactual_dilution_diagnosis.src.dilution_benchmark import (
    MockDilutionRuntime,
    build_fixed_evidence_cases,
    evaluate_dilution_grid,
)


def test_counterfactual_dilution_mock_curve() -> None:
    cases = build_fixed_evidence_cases(n_hidden=8, n_invariant=2, seed=2026)
    res = evaluate_dilution_grid(MockDilutionRuntime(), cases, k_values=[0, 2, 4, 8])
    assert res["dilution_curve"]["k_0"]["llm_exact_rate"] == 1.0
    assert res["dilution_curve"]["k_8"]["llm_exact_rate"] == 0.0
    assert res["dilution_curve"]["k_8"]["symbolic_rule_exact_rate"] == 1.0
    assert res["invariant_controls"]["k_4"]["llm_invariant_retention_rate"] == 1.0
