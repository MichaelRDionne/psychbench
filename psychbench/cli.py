"""CLI entrypoint for psychbench."""
from __future__ import annotations

import argparse
from pathlib import Path

from .gates import verify_manifest
from .runner import compare_paired, evaluate_target, gated_reference_orchestrator, load_dev_charts, naive_carry_forward

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(prog="psychbench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run offline baseline vs gated orchestrator demo.")
    p_demo.add_argument("--check-gate", action="store_true", help="Exit non-zero unless gated orchestrator passes 100%%.")
    p_demo.add_argument("--max-cost-usd", type=float, default=5.0)

    p_ver = sub.add_parser("verify-manifest", help="Verify SHA-256 commitments in benchmarks/MANIFEST.sha256.")
    p_ver.add_argument("--holdout-dir", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "verify-manifest":
        ok, errs = verify_manifest(ROOT / "benchmarks" / "MANIFEST.sha256", ROOT, args.holdout_dir)
        if not ok:
            print("MANIFEST VERIFICATION FAILED:", errs)
            return 1
        print("MANIFEST VERIFIED OK")
        return 0

    charts = load_dev_charts(ROOT / "data" / "dev_charts.jsonl")
    naive = evaluate_target(charts, naive_carry_forward, "naive_carry_forward", max_cost_usd=args.max_cost_usd)
    gated = evaluate_target(charts, gated_reference_orchestrator, "gated_reference_orchestrator", max_cost_usd=args.max_cost_usd)
    paired = compare_paired(naive, gated)
    for s in (naive, gated):
        lo, hi = s.wilson_ci_95
        print(f"{s.target_name}: {s.passed}/{s.n_charts} ({s.pass_rate:.0%}, 95% Wilson CI [{lo:.1%}, {hi:.1%}])")
    print(f"Paired McNemar exact p={paired['mcnemar_p']:.4f} (gated_only={paired['b_only']}, naive_only={paired['a_only']})")
    if args.check_gate and gated.passed != gated.n_charts:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
