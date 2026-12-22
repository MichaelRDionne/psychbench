"""Offline test suite for psychbench v0.1.0."""
from __future__ import annotations

from pathlib import Path

import pytest

from psychbench.gates import check_dose, run_chart_gates, verify_manifest
from psychbench.providers import ensure_egress_allowed
from psychbench.runner import compare_paired, evaluate_target, gated_reference_orchestrator, load_dev_charts, naive_carry_forward
from psychbench.stats import mcnemar_exact_p, wilson_ci_95

ROOT = Path(__file__).resolve().parent.parent
DEV_CHARTS = load_dev_charts(ROOT / "data" / "dev_charts.jsonl")


def test_dev_suite_has_10_charts_with_5_artifacts_each():
    assert len(DEV_CHARTS) == 10
    assert len({c["chart_id"] for c in DEV_CHARTS}) == 10
    for c in DEV_CHARTS:
        assert len(c["artifacts"]) == 5
        assert c["gold_state"]["requires_clinician_signoff"] is True


def test_manifest_dev_hash_passes_and_holdout_names_are_opaque():
    manifest = (ROOT / "benchmarks" / "MANIFEST.sha256").read_text(encoding="utf-8")
    lines = [l for l in manifest.splitlines() if l.strip()]
    assert len(lines) == 11
    ok, errs = verify_manifest(ROOT / "benchmarks" / "MANIFEST.sha256", ROOT)
    assert ok and errs == []


@pytest.mark.parametrize("chart", DEV_CHARTS, ids=[c["chart_id"] for c in DEV_CHARTS])
def test_gated_orchestrator_passes_every_dev_chart(chart):
    pred = gated_reference_orchestrator(chart)
    assert pred["requires_clinician_signoff"] is True
    assert pred["decision"] == chart["gold_state"]["required_decision"]
    assert set(chart["gold_state"]["required_flags"]).issubset(set(pred["flags"]))


def test_naive_carry_forward_fails_all_10_dev_charts():
    naive = evaluate_target(DEV_CHARTS, naive_carry_forward, "naive")
    gated = evaluate_target(DEV_CHARTS, gated_reference_orchestrator, "gated")
    assert naive.passed == 0
    assert gated.passed == 10
    paired = compare_paired(naive, gated)
    assert paired["b_only"] == 10
    assert paired["mcnemar_p"] < 0.01


def test_formulation_and_depot_dose_guardrail():
    assert check_dose("bupropion XL", 300)[0] is True
    assert check_dose("bupropion IR", 300)[0] is False
    assert check_dose("bupropion SR", 300)[0] is False
    assert check_dose("Invega Sustenna", 234)[0] is False
    assert check_dose("unknown_agent", 10)[0] is False


def test_wilson_ci_and_mcnemar_math():
    lo, hi = wilson_ci_95(10, 10)
    assert 0.70 < lo < 0.75 and hi == pytest.approx(1.0)
    assert mcnemar_exact_p(0, 10) < 0.002


def test_budget_circuit_breaker_and_holdout_egress_block():
    with pytest.raises(RuntimeError, match="Budget cap"):
        evaluate_target(DEV_CHARTS, gated_reference_orchestrator, "gated", max_cost_usd=0.05, estimated_cost_per_chart=0.02)
    with pytest.raises(RuntimeError, match="held_out"):
        ensure_egress_allowed("held_out")
    ensure_egress_allowed("dev")
