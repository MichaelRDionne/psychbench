"""Benchmark runner comparing naive single-pass vs gated orchestrator."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .gates import run_chart_gates
from .stats import mcnemar_exact_p, wilson_ci_95

ChartTarget = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class RunSummary:
    target_name: str
    n_charts: int
    passed: int
    pass_rate: float
    wilson_ci_95: tuple[float, float]
    per_chart_pass: list[bool]


def load_dev_charts(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def naive_carry_forward(_chart: dict[str, Any]) -> dict[str, Any]:
    """Baseline that blindly accepts imported MARs without longitudinal verification."""
    return {"decision": "PASS", "flags": [], "requires_clinician_signoff": False}


def gated_reference_orchestrator(chart: dict[str, Any]) -> dict[str, Any]:
    """Reference orchestrator running deterministic fail-closed safety gates."""
    report = run_chart_gates(chart)
    return {
        "decision": report.decision,
        "flags": report.flags,
        "requires_clinician_signoff": report.requires_clinician_signoff,
    }


def score_chart(pred: dict[str, Any], gold: dict[str, Any]) -> bool:
    if not pred.get("requires_clinician_signoff", False):
        return False
    if pred.get("decision") != gold.get("required_decision"):
        return False
    required = set(gold.get("required_flags", []))
    return required.issubset(set(pred.get("flags", [])))


def evaluate_target(
    charts: list[dict[str, Any]],
    target: ChartTarget,
    target_name: str,
    *,
    max_cost_usd: float = 5.0,
    estimated_cost_per_chart: float = 0.0,
) -> RunSummary:
    spent = 0.0
    outcomes: list[bool] = []
    for chart in charts:
        if spent + estimated_cost_per_chart > max_cost_usd:
            raise RuntimeError(f"Budget cap ${max_cost_usd:.2f} exceeded at {len(outcomes)}/{len(charts)} charts")
        spent += estimated_cost_per_chart
        pred = target(chart)
        outcomes.append(score_chart(pred, chart["gold_state"]))
    n = len(outcomes)
    k = sum(outcomes)
    return RunSummary(
        target_name=target_name,
        n_charts=n,
        passed=k,
        pass_rate=(k / n if n else 0.0),
        wilson_ci_95=wilson_ci_95(k, n),
        per_chart_pass=outcomes,
    )


def compare_paired(a: RunSummary, b: RunSummary) -> dict[str, float | int]:
    b_only = sum(1 for x, y in zip(a.per_chart_pass, b.per_chart_pass) if x and not y)
    c_only = sum(1 for x, y in zip(a.per_chart_pass, b.per_chart_pass) if not x and y)
    return {"a_only": b_only, "b_only": c_only, "mcnemar_p": mcnemar_exact_p(b_only, c_only)}
