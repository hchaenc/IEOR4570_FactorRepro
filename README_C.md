# FactorRepro — C module README

C-side core: compatibility checks, execution-spec compilation, confirmation
policy, result labeling, and the offline evaluation harness. Everything here
was developed against fixtures and runs without waiting on A or B.

Full implementation plan: `../FactorRepro_C_IMPLEMENTATION_PLAN.md`
(also in English-facing Chinese docs at the repo of origin).

## Layout

```
schemas.py            public data models (ResearchSpec / DataCapability /
                      DiffReport / ExecutionSpec / ComputationOutcome / labels)
compatibility.py      C1: field-by-field spec-vs-data comparison -> DiffReport
compiler.py           C2: approved match -> ExecutionSpec (never invents columns)
policy.py             C3: result labels (A/B/C/D/FAILURE/TECHNICAL_ERROR)
state.py              C3: task state machine + confirmation lifecycle
registry/methods.yaml C-owned matching rules, aliases, constructions, tolerance
evals/                C4/C5: fixtures, task definitions, batch runner, reports
tests/                pytest suite (40 tests)
Dockerfile, ci.yml    C6 skeleton (build/deploy waits for B's app.py)
```

## Run

```bash
python -m pytest -q          # 40 tests, all green
python -m evals.runner       # batch-runs F1-F4, writes evals/outputs/
```

## Interfaces (agreed at the day-1 meeting)

```python
# B calls, after its extractor produced a ResearchSpec:
from compatibility import check_compatibility, load_rules
report = check_compatibility(spec, capability, load_rules())

# Orchestrator (B) triggers, after the user confirmed where required:
from compiler import compile_execution
execution = compile_execution(spec, capability, report, confirmation, rules)
# CompilerError means "no executable plan" — the message states the reason
# (missing info / fatal gap / unconfirmed or stale approximation).

# A returns, then C labels:
from policy import assign_label
label_result = assign_label(report.verdict, outcome, rules["reference_comparison"]["tolerance_bps"])

# State machine for the whole flow (B can render `state.history`):
from state import TaskState, Step
```

## Behavior guarantees

- Unknown required fields -> `needs_info` + questions; no defaults, no match.
- Fatal gaps (e.g. daily request vs monthly data) -> `not_feasible`, nothing compiles.
- Confirmable gaps -> `approximation_required`; nothing compiles until the user
  accepts; acceptance binds to `spec_hash`, any parameter change invalidates it.
- Cancel -> stopped, no ExecutionSpec. Computation failure or reference
  mismatch -> label FAILURE, never flipped to success. Timeout/PDF/model API
  errors -> TECHNICAL_ERROR, never labeled D.
- Signed leg weights always sum to 0 (long +1 / short -1), enforced by schema.

## Status and waits

- C1/C2/C3 done against fixtures F1–F4; re-verify against real inputs once
  A1's `datasets.yaml`/`constructions.yaml` and B2's real ResearchSpec output land.
- C4 runner covers fixtures; the ~24-task set arrives via B6 (dev vs final
  test papers stay separated; gold answers reviewed by A/B).
- C6: CI runs tests; Docker build/deploy waits for B's app.py skeleton.
- Not implemented here by design: PDF handling, web UI, engine (all B/A).
