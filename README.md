# psychbench

Longitudinal psychiatric record reconciliation benchmark with deterministic, fail-closed safety gates.

> **Synthetic-data & scope boundary:** 20 fully fictional synthetic longitudinal psychiatric charts written from scratch (`10` public `dev` + `10` private SHA-256-committed `held_out`; `100` total clinical artifacts; zero PHI, zero real-patient data or composites, not a medical device).

## Why this exists
Single-turn evaluations miss the failure modes that break real longitudinal psychiatric care: stale imported medication lists re-introducing discontinued drugs, missed lamotrigine re-titration holds, silent ASR phonetic substitutions (`"close a pin"` for `clozapine`), serial QTcF prolongation, expired REMS/renal labs, cross-provider contradictions requiring abstention, and prompt injections buried in external referrals.

## Architecture
```text
5-Artifact Synthetic Chart (intake -> follow-up -> consult/discharge -> telehealth -> FHIR MAR/labs)
  └─► Deterministic Safety Gates (ASR canary + formulation/depot dose + monitoring + injection)
        └─► Fail-Closed Decision (BLOCK_OR_HOLD / HOLD_FOR_CLINICIAN_VERIFICATION, signoff=True)
```

## Quickstart
```bash
PYTHONPATH=. pytest -v
python3 -m psychbench verify-manifest
python3 -m psychbench demo --check-gate
```

## Pilot Statistical Note (`v0.1.0`)
With `n=10` charts per split, `psychbench` reports exact `k/10` counts, chart-level **95% Wilson score intervals**, and paired **McNemar exact p-values** rather than uncalibrated headline percentages.

## License
MIT — see [`LICENSE`](LICENSE).
