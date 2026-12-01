# FactorRepro — C module README

C-side core: compatibility checks, execution-spec compilation, confirmation
policy, result labeling, and the offline evaluation harness. Everything here
was developed against fixtures and runs without waiting on A or B.

Full implementation plan: `../FactorRepro_C_IMPLEMENTATION_PLAN.md`
(also in English-facing Chinese docs at the repo of origin).

## Layout

```
factorrepro/schemas.py         public data models (ResearchSpec / DataCapability / DiffReport /
                               ExecutionSpec / ComputationOutcome / labels)
factorrepro/compatibility.py   C1: field-by-field spec-vs-data comparison -> DiffReport
factorrepro/compiler.py        C2: approved match -> ExecutionSpec (never invents columns);
                               plan_execution(): the real-data entry point B's orchestrator calls
factorrepro/bridge.py          B's paper table (research_spec.py) -> C's ResearchSpec
factorrepro/policy.py          C3: result labels (A/B/C/D/FAILURE/TECHNICAL_ERROR)
factorrepro/state.py           C3: task state machine + confirmation lifecycle
registry/methods.yaml          C-owned matching rules, aliases, required fields, candidate presets,
                               fixture construction templates, tolerance
evals/                         C4/C5: fixtures, task definitions, batch runner, reports
tests/                         pytest suite (test_compatibility, test_compiler, test_policy,
                               test_schemas, test_state, test_pipeline_fixtures, test_integration)
```

A-side pieces C relies on: `factorrepro/engine/capability.py` builds a `DataCapability` from
`registry/datasets.yaml` (its `capability` block) and the snapshot manifest;
`factorrepro/engine/execute.py` runs an `ExecutionSpec` and returns a `ComputationOutcome`.

## Run

```bash
uv run pytest -q             # whole project (A, B, C)
uv run python -m evals.runner  # batch-runs F1-F4, writes evals/outputs/
```

## Interfaces

```python
# Real data, from B's orchestrator (factorrepro/orchestrator.py -> plan()):
from factorrepro.compiler import plan_execution
plan = plan_execution(b_research_spec, start=None, end=None)
# -> {"status": exact | approximate | needs_information | unsupported, "differences", "missing",
#     "execution": {"preset_id", "dataset_id", "legs": [{"column", "weight"}], "start", "end"},
#     "requires_confirmation", "explanation", "candidates", "label_target", "execution_spec"}
# Every candidate preset in methods.yaml `presets_by_method` is checked; the best verdict wins.

# Lower level (fixtures, evals):
from factorrepro.compatibility import check_compatibility, load_rules
report = check_compatibility(spec, capability, load_rules())
from factorrepro.compiler import compile_execution
execution = compile_execution(spec, capability, report, confirmation, rules, preset_id=None)
from factorrepro.engine.execute import run_execution_spec
outcome, payload = run_execution_spec(execution)
from factorrepro.policy import assign_label
label_result = assign_label(report.verdict, outcome, rules["reference_comparison"]["tolerance_bps"])
```

Units and tolerance: the engine and the official series are in percent per month; no unit conversion is
applied. Tolerance is 2 bps (0.02 percent), the same as `engine/reference.py` DEFAULT_TOL_PCT; a test
checks they agree.

Sample window: the paper's sample is run as stated; if the data does not cover it, the clipped window
is a confirmable difference. Dates the user types in override the paper's and are clipped with a note.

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

- C1/C2/C3 run against fixtures F1–F4 and against the real snapshot through
  `plan_execution` (tests/test_integration.py).
- C4 runner covers fixtures; the ~24-task set arrives via B6 (dev vs final
  test papers stay separated; gold answers reviewed by A/B).
- C6: CI runs the whole suite with uv (same lock file as the Docker image).
- Not implemented here by design: PDF handling, web UI, engine (all B/A).
