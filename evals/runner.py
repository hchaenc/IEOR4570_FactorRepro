"""C4: batch runner over task definitions.

Runs the C-side pipeline (compatibility -> compiler -> labeling) for each
task using fixture inputs. Adapter points for B (research spec extraction)
and A (engine computation) are explicit parameters: until integration, tasks
inject fixture outcomes; afterwards they inject real module outputs.

Usage (from the project root):  python -m evals.runner
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml

from factorrepro.compatibility import check_compatibility, load_rules
from factorrepro.compiler import CompilerError, compile_execution
from factorrepro.policy import assign_label
from factorrepro.schemas import (
    ComputationOutcome,
    DataCapability,
    ResearchSpec,
    Verdict,
    compute_spec_hash,
)
from factorrepro.state import Step, TaskState

FIXTURES_DIR = ROOT / "evals" / "fixtures"
TASKS_FILE = ROOT / "evals" / "tasks" / "fixtures_tasks.yaml"
OUTPUTS_DIR = ROOT / "evals" / "outputs"


def _load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def run_c_pipeline(
    task_id: str,
    spec: ResearchSpec,
    cap: DataCapability,
    rules: dict,
    user_action: str,
    outcome: Optional[ComputationOutcome],
):
    """Run compatibility -> compile -> label, driving the state machine.

    user_action: "none" | "accept" | "cancel"
    outcome: optional ComputationOutcome (fixture stub now, A's output later)

    Returns (state, execution_spec_or_None, label_result_or_None).
    """
    state = TaskState(task_id=task_id, spec_id=spec.spec_id)
    diff = check_compatibility(spec, cap, rules)
    state.record_checked(diff.verdict)

    if diff.verdict == Verdict.NEEDS_INFO:
        state.to_waiting_user("required fields unknown; waiting for the user")
        return state, None, None

    if diff.verdict == Verdict.NOT_FEASIBLE:
        tolerance = rules["reference_comparison"]["tolerance_bps"]
        label_result = assign_label(diff.verdict, None, tolerance)
        state.to_labeled(label_result.label.value)
        return state, None, label_result

    if diff.verdict == Verdict.APPROXIMATION_REQUIRED:
        state.open_confirmation(compute_spec_hash(spec))
        if user_action == "cancel":
            state.cancel_confirmation()
            return state, None, None
        if user_action != "accept":
            return state, None, None  # stays pending_confirmation
        state.accept_confirmation()

    try:
        execution = compile_execution(spec, cap, diff, state.confirmation, rules)
    except CompilerError as exc:
        state.to_stopped(f"compiler refused: {exc}")
        return state, None, None

    state.to_compiled()

    if outcome is None:
        return state, execution, None

    state.to_computed()
    tolerance = rules["reference_comparison"]["tolerance_bps"]
    label_result = assign_label(diff.verdict, outcome, tolerance)
    state.to_labeled(label_result.label.value)
    return state, execution, label_result


def run_task(task: dict, rules: dict) -> dict:
    fdir = FIXTURES_DIR / task["fixture"]
    spec = ResearchSpec(**_load_yaml(fdir / "research_spec.yaml"))
    cap = DataCapability(**_load_yaml(fdir / "data_capability.yaml"))
    outcome = None
    if task.get("outcome_file"):
        outcome = ComputationOutcome(**_load_yaml(fdir / task["outcome_file"]))

    state, execution, label_result = run_c_pipeline(
        task_id=task["task_id"],
        spec=spec,
        cap=cap,
        rules=rules,
        user_action=task.get("user_action", "none"),
        outcome=outcome,
    )

    verdict = state.verdict.value if state.verdict else None
    label = label_result.label.value if label_result else None
    correct = task.get("expected_verdict") == verdict and (
        task.get("expected_label") is None or task.get("expected_label") == label
    )
    return {
        "task_id": task["task_id"],
        "fixture": task["fixture"],
        "category": task.get("category", ""),
        "expected_verdict": task.get("expected_verdict"),
        "verdict": verdict,
        "expected_label": task.get("expected_label"),
        "label": label,
        "executed": execution is not None,
        "approximations": len(execution.approximations) if execution else 0,
        "final_step": state.step.value,
        "correct": correct,
        "failure_step": None,
        "notes": list(label_result.notes) if label_result else [],
    }


def main() -> None:
    rules = load_rules()
    tasks = _load_yaml(TASKS_FILE)["tasks"]
    records = [run_task(t, rules) for t in tasks]

    from evals.report import summarize, write_outputs

    summary = summarize(records)
    write_outputs(records, summary, OUTPUTS_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
