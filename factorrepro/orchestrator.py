"""Call order: B (extract) -> C (match/compile) -> A (compute) -> report.

Owner: B. One function per user-visible step, all returning JSON-ready dicts so app.py stays thin:

  read_paper(goal, doc)              -> ResearchSpec + retrieval/critic logs           (B)
  plan(spec, start, end)             -> match status, differences, execution, plan_hash (C)
  execute(spec, plan, approval)      -> numbers from the engine + report                (A, then B's report)
  run(...)                           -> all three, stopping wherever the user must answer first

Hard rules this module enforces (they do not depend on the UI):
  - nothing is computed when C says needs_information / unsupported;
  - an approximate plan is computed only with approval == its plan_hash; changing the paper spec, dates or
    plan changes the hash, so an old approval no longer works;
  - every number in the report text comes from the engine payload; the model writes no numbers;
  - a technical failure (PDF, model call, timeout) is reported as such, never as "cannot be replicated".

C's interface. Until factorrepro.compiler.plan_execution exists, `_interim_plan` below stands in. It is a
deliberately small placeholder so B and the UI can be developed: C replaces it, it is not C's logic.
Expected return of C's plan_execution(spec: ResearchSpec, start: str|None, end: str|None) -> dict:
  {"status": "exact" | "approximate" | "needs_information" | "unsupported",
   "differences": [{"field", "paper", "data", "severity": "blocking"|"approximation"|"unverified"}],
   "missing": [field names the user must supply],
   "execution": {"preset_id"?, "dataset_id", "legs": [{"column", "weight"}], "start", "end"} | None,
   "requires_confirmation": bool, "explanation": str}
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from factorrepro import critic as critic_mod
from factorrepro import extractor
from factorrepro.llm import LLM, LLMError, default_llm
from factorrepro.research_spec import ResearchSpec
from factorrepro.retrieval import PaperDocument

TIME_BUDGET_S = 240.0


class PipelineTimeout(RuntimeError):
    pass


@dataclass
class StepTimer:
    started: float = field(default_factory=time.monotonic)
    budget: float = TIME_BUDGET_S
    steps: dict[str, float] = field(default_factory=dict)

    @property
    def deadline(self) -> float:
        return self.started + self.budget

    def check(self, step: str) -> None:
        if time.monotonic() > self.deadline:
            raise PipelineTimeout(f"stopped before '{step}': the {self.budget:.0f}s time budget was used up")

    def done(self, step: str, t0: float) -> None:
        self.steps[step] = round(time.monotonic() - t0, 3)


# ------------------------------------------------------------------ B: read the paper

class _ReportingLLM:
    """Passes each call to the real model and reports when it starts and ends, so the UI can show that the
    model is working (a model call is the longest silent part of reading a paper). Nothing else changes."""

    def __init__(self, llm: LLM, on_progress: Callable[[str, dict], None]) -> None:
        object.__setattr__(self, "_llm", llm)
        object.__setattr__(self, "_on", on_progress)

    def __getattr__(self, name: str):
        return getattr(self._llm, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._llm, name, value)

    def json(self, system: str, user: str, purpose: str) -> dict:
        self._on("model", {"purpose": purpose, "state": "start"})
        t0, ok = time.monotonic(), False
        try:
            out = self._llm.json(system, user, purpose)
            ok = True
            return out
        finally:
            info = {"purpose": purpose, "state": "done", "ok": ok, "seconds": round(time.monotonic() - t0, 2)}
            calls = getattr(self._llm, "calls", None)
            if ok and calls:
                last = calls[-1]
                for k in ("input_tokens", "output_tokens", "attempts"):
                    if getattr(last, k, None) is not None:
                        info[k] = getattr(last, k)
            self._on("model", info)


def read_paper(doc: PaperDocument, goal: str, use_critic: bool = True, llm: LLM | None = None,
               timer: StepTimer | None = None,
               on_progress: Callable[[str, dict], None] | None = None) -> dict:
    llm = llm or default_llm()
    timer = timer or StepTimer()
    if hasattr(llm, "deadline"):
        llm.deadline = timer.deadline  # model retries/backoff never run past the time budget
    model = _ReportingLLM(llm, on_progress) if on_progress else llm
    timer.check("extract")
    t0 = time.monotonic()
    if on_progress:
        on_progress("phase", {"name": "extract"})
    ext = extractor.extract(doc, goal, model, deadline=timer.deadline - 60,
                            on_tool=(lambda call: on_progress("tool", call)) if on_progress else None)
    timer.done("extract", t0)
    critic_report = None
    if use_critic:
        timer.check("critic")
        t0 = time.monotonic()
        if on_progress:
            on_progress("phase", {"name": "critic"})
        critic_report = critic_mod.review(doc, goal, ext, model)
        spec = critic_report.spec_after
        timer.done("critic", t0)
    else:
        if on_progress:
            on_progress("phase", {"name": "verify"})
        spec = ext.spec.model_copy(deep=True)
        extractor.verify_evidence(spec, doc)
        extractor.enforce_evidence(spec)
    tool_calls = list(ext.tool_calls)
    if critic_report:
        tool_calls.append({"agent": "Critic", "name": "review", "args": {"pages": critic_report.pages_checked},
                           "result": f"verdict={critic_report.verdict}; accepted issues="
                                     f"{len(critic_report.accepted_issues)}; automatic checks="
                                     f"{len(critic_report.rule_issues)}; changes={len(critic_report.changes)}"
                                     + (f"; kept after revision: {', '.join(critic_report.kept_fields)}"
                                        if critic_report.kept_fields else "")})
        if on_progress:
            on_progress("tool", tool_calls[-1])
    for note in _retry_notes(getattr(llm, "calls", [])):
        tool_calls.append(note)
        if on_progress:
            on_progress("tool", note)
    return {
        "paper": doc.to_meta(),
        "spec": spec.model_dump(),
        "unknown_fields": spec.unknown_fields(),
        "extraction": ext.to_dict(),
        "critic": critic_report.to_dict() if critic_report else None,
        "tool_calls": tool_calls,
        "llm_calls": [c.to_dict() for c in getattr(llm, "calls", [])],
        "timings": dict(timer.steps),
    }


def _retry_notes(calls) -> list[dict]:
    """One trace entry per model call that needed retries, so waiting on rate limits is visible."""
    notes = []
    for c in calls:
        if getattr(c, "attempts", 1) <= 1:
            continue
        agent = "Critic" if c.purpose.startswith("critic") else "Extractor"
        errors = ", ".join(c.retry_errors) or "transient error"
        notes.append({"agent": agent, "name": "model_retry",
                      "args": {"purpose": c.purpose, "attempts": c.attempts},
                      "result": f"{c.attempts} attempts, {c.retry_wait_s:.0f}s waiting ({errors}); "
                                f"{'succeeded' if c.ok else 'failed'}"})
    return notes


# ------------------------------------------------------------------ C: match and compile

def plan_hash(spec: ResearchSpec, plan: dict) -> str:
    """Approval token: changes whenever the paper spec values, dates, execution or differences change."""
    body = {"spec": spec.values(), "status": plan.get("status"), "execution": plan.get("execution"),
            "differences": plan.get("differences")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:20]


def plan(spec: ResearchSpec, start: str | None = None, end: str | None = None) -> dict:
    try:
        from factorrepro.compiler import plan_execution  # C's implementation, when it exists
    except ImportError:
        out = _interim_plan(spec, start, end)
    else:
        out = dict(plan_execution(spec, start=start, end=end))
        out.setdefault("interim", False)
    out["plan_hash"] = plan_hash(spec, out)
    return out


# Placeholder until C's compiler lands. Keep it boring: family -> preset, and any field it cannot
# confirm is a difference the user must approve. It never reports "exact" for an unknown field.
_INTERIM_PRESETS = {
    "value": ("hml_2x3", {"sort_shape": "2x3", "weighting": "value", "frequency": "monthly", "market": "us"}),
    "momentum": ("mom_2x3", {"sort_shape": "2x3", "weighting": "value", "frequency": "monthly", "market": "us",
                             "formation_start_lag": 12, "formation_end_lag": 2}),
    "profitability": ("rmw_2x3", {"sort_shape": "2x3", "weighting": "value", "frequency": "monthly", "market": "us"}),
    "investment": ("cma_2x3", {"sort_shape": "2x3", "weighting": "value", "frequency": "monthly", "market": "us"}),
}


def _interim_plan(spec: ResearchSpec, start: str | None, end: str | None) -> dict:
    v = spec.values()
    fam = v.get("factor_family")
    base = {"interim": True, "missing": [], "differences": [], "execution": None, "requires_confirmation": False}
    if fam is None:
        return dict(base, status="needs_information", missing=["factor_family"],
                    explanation="The paper text did not identify which factor to build.")
    if fam not in _INTERIM_PRESETS:
        return dict(base, status="unsupported",
                    explanation=f"No construction for factor family '{fam}' in the current data library.")
    preset, data_says = _INTERIM_PRESETS[fam]
    diffs = []
    for f, data_v in data_says.items():
        paper_v = v.get(f)
        if paper_v is None:
            diffs.append({"field": f, "paper": None, "data": data_v, "severity": "unverified"})
        elif str(paper_v) != str(data_v):
            diffs.append({"field": f, "paper": paper_v, "data": data_v, "severity": "approximation"})
    blocking = [d for d in diffs if d["field"] == "frequency" and d["severity"] == "approximation"]
    if blocking:
        return dict(base, status="unsupported", differences=diffs,
                    explanation=f"The paper uses {v['frequency']} returns; only monthly data is available.")
    start = start or v.get("sample_start")
    end = end or v.get("sample_end")
    execution = {"preset_id": preset, "start": start, "end": end}
    status = "approximate" if diffs else "exact"
    return dict(base, status=status, differences=diffs, execution=execution,
                requires_confirmation=bool(diffs),
                explanation=("Matches the data library on every checked field." if not diffs else
                             f"{len(diffs)} field(s) differ from or are not confirmed against the data; "
                             "approve to run as an approximation."))


# ------------------------------------------------------------------ A: compute, then report

def _engine_compute(execution: dict) -> dict:
    try:
        from factorrepro.engine import constructions, metrics, reference
    except ImportError as e:  # A's branch not merged yet
        raise RuntimeError(f"computation engine not available ({e}); merge A's engine first") from e
    if not hasattr(constructions, "compute_long_short"):  # only the empty skeleton is present
        raise RuntimeError("computation engine not available: factorrepro/engine is still the empty "
                           "skeleton; merge A's engine (branch a-french-data) first")
    start, end = execution.get("start"), execution.get("end")
    if execution.get("preset_id"):
        ls = constructions.spec_from_preset(execution["preset_id"], start=start, end=end)
    else:
        legs = tuple(constructions.Leg(l["column"], float(l["weight"])) for l in execution["legs"])
        ls = constructions.LongShortSpec(execution["dataset_id"], legs, start, end,
                                         construction_id=execution.get("construction_id"))
    result = constructions.compute_long_short(ls)
    cmp = reference.compare_to_preset_reference(result, execution.get("preset_id"))
    return metrics.export_payload(result, cmp)


def _analysis(spec: ResearchSpec, execution: dict) -> dict:
    """A's 'does it still work?' extras (paper sample vs after, CAPM / FF5+Mom alpha). Never fails the run."""
    try:
        from factorrepro.engine import analysis
        return analysis.analyze_execution(execution, spec.sample_start.value, spec.sample_end.value)
    except Exception as e:  # noqa: BLE001 - optional extras; the main result stands without them
        return {"error": f"{type(e).__name__}: {e}"}


def _clip_to_data(execution: dict) -> tuple[dict, list[str]]:
    """Clip requested dates to the dataset's coverage; say so instead of failing silently."""
    notes = []
    try:
        from factorrepro.engine import constructions, loader
        preset = execution.get("preset_id")
        ds = constructions.list_presets()[preset]["dataset"] if preset else execution["dataset_id"]
        idx = loader.load_dataset(ds).index
    except Exception:  # noqa: BLE001 - engine missing: compute step will report it
        return execution, notes
    ex = dict(execution)
    first, last = str(idx[0]), str(idx[-1])
    if ex.get("start") and ex["start"] < first:
        notes.append(f"requested start {ex['start']} is before the data ({first}); using {first}")
        ex["start"] = first
    if ex.get("end") and ex["end"] > last:
        notes.append(f"requested end {ex['end']} is after the data ({last}); using {last}")
        ex["end"] = last
    return ex, notes


def grade(plan_out: dict, payload: dict | None) -> str:
    """Report label (dev plan 4.4). C's policy will own this; same rules meanwhile."""
    status = plan_out.get("status")
    if status in ("needs_information", "unsupported") or payload is None:
        return "D"
    if status == "approximate":
        return "C"
    if payload.get("reference") is None:
        return "B"
    return "A" if payload.get("validated") else "C"


def report_text(spec: ResearchSpec, plan_out: dict, payload: dict | None, label: str, notes: list[str]) -> str:
    """Plain report. Every number is formatted from the engine payload."""
    lines = []
    fam = spec.factor_family.value or "unknown factor"
    lines.append(f"Target: {spec.target_description or fam}.")
    lines.append(f"Match: {plan_out.get('status')} - {plan_out.get('explanation', '')}")
    for d in plan_out.get("differences", []):
        lines.append(f"  - {d['field']}: paper={d['paper']!r}, data={d['data']!r} ({d['severity']})")
    if payload:
        m = payload["metrics"]
        lines.append(f"Computed {payload['construction'].get('construction_id') or 'long-short'} on "
                     f"{payload['construction']['dataset_id']} (snapshot {payload['construction']['snapshot']}), "
                     f"{m['start']} to {m['end']}, {m['n_months']} months.")
        lines.append(f"Mean {m['mean_monthly']:.3f}% per month (t = {m['t_stat']:.2f}), "
                     f"annualised volatility {m['vol_annual']:.2f}%, mean/vol ratio {m['sharpe_annual']:.2f}.")
        ref = payload.get("reference")
        if ref:
            if ref["n_overlap"]:
                lines.append(f"Reference {ref['reference_dataset']}:{ref['reference_column']}: "
                             f"mean abs error {ref['mean_abs_error'] * 100:.3f} bps, max "
                             f"{ref['max_abs_error'] * 100:.3f} bps ({ref['max_error_month']}), "
                             f"{ref['n_overlap']} months compared, "
                             f"{len(ref['missing_in_computed'])} missing -> {'PASS' if ref['passed'] else 'FAIL'}.")
            for dg in ref.get("diagnoses") or []:
                lines.append(f"  - {dg}")
            if plan_out.get("status") == "approximate":
                lines.append("  This check validates the substitute construction that was run, not the paper's "
                             "own method; the paper's numbers were not reproduced.")
        else:
            lines.append("No official series with the same definition; result is not externally verified.")
    for n in notes:
        lines.append(f"Note: {n}")
    unk = spec.unknown_fields()
    if unk:
        lines.append(f"Not stated in the paper (left unknown): {', '.join(unk)}.")
    lines.append(f"Label {label}: " + {
        "A": "rebuilt from public portfolios and matches the reference.",
        "B": "rebuilt; no independent reference to compare against.",
        "C": "partial or approximate; see the differences above.",
        "D": "not run; see what is missing above.",
    }[label])
    return "\n".join(lines)


def execute(spec: ResearchSpec, plan_out: dict, approval: str | None = None) -> dict:
    status = plan_out.get("status")
    base = {"plan": plan_out, "payload": None}
    if status in ("needs_information", "unsupported") or not plan_out.get("execution"):
        label = grade(plan_out, None)
        return dict(base, status=status, label=label, report=report_text(spec, plan_out, None, label, []))
    if plan_out.get("requires_confirmation"):
        if approval == "cancel":
            return dict(base, status="cancelled", label="D",
                        report="Cancelled: the approximate plan was not run.")
        if approval != plan_out["plan_hash"]:
            return dict(base, status="needs_confirmation", label=None,
                        report="This plan differs from the paper. Review the differences and approve to run it.")
    execution, notes = _clip_to_data(plan_out["execution"])
    try:
        payload = _engine_compute(execution)
    except Exception as e:  # noqa: BLE001 - engine errors carry their own explanation
        return dict(base, status="failed", label=None, error=f"{type(e).__name__}: {e}",
                    report=f"Computation failed (technical problem, not a verdict on the paper): {e}")
    payload["analysis"] = _analysis(spec, execution)
    label = grade(plan_out, payload)
    if plan_out.get("interim") and label == "A":
        notes.append("method match was checked by the interim matcher, not C's compiler")
    return dict(base, status="completed", label=label, payload=payload, approximate=status == "approximate",
                report=report_text(spec, plan_out, payload, label, notes))


# ------------------------------------------------------------------ whole run

def run(doc: PaperDocument, goal: str, spec: dict | ResearchSpec | None = None, start: str | None = None,
        end: str | None = None, approval: str | None = None, use_critic: bool = True,
        llm: LLM | None = None) -> dict[str, Any]:
    """Extract (unless the browser sends back an already-extracted spec), plan, and execute if allowed."""
    timer = StepTimer()
    out: dict[str, Any] = {"paper": doc.to_meta(), "tool_calls": []}
    try:
        if spec is None:
            from factorrepro.compiler import requested_window_issue

            if requested_window_issue(start, end):
                spec_obj = ResearchSpec(paper_id=doc.paper_id, user_goal=goal)
            else:
                reading = read_paper(doc, goal, use_critic=use_critic, llm=llm, timer=timer)
                out.update(reading)
                spec_obj = ResearchSpec.model_validate(reading["spec"])
        else:
            spec_obj = spec if isinstance(spec, ResearchSpec) else ResearchSpec.model_validate(spec)
            if spec_obj.paper_id != doc.paper_id:
                raise ValueError("the spec belongs to a different paper; extract again")
            out["spec"] = spec_obj.model_dump()
        timer.check("plan")
        t0 = time.monotonic()
        plan_out = plan(spec_obj, start, end)
        timer.done("plan", t0)
        out["tool_calls"].append({"agent": "Compiler", "name": "plan_execution",
                                  "args": {"start": start, "end": end},
                                  "result": f"{plan_out['status']}; {len(plan_out.get('differences', []))} differences"})
        timer.check("compute")
        t0 = time.monotonic()
        ex = execute(spec_obj, plan_out, approval)
        timer.done("compute", t0)
        if ex.get("payload"):
            m = ex["payload"]["metrics"]
            out["tool_calls"].append({"agent": "Engine", "name": "compute_long_short",
                                      "args": plan_out.get("execution") or {},
                                      "result": f"{m['n_months']} months, validated={ex['payload']['validated']}"})
        out.update(ex)
    except PipelineTimeout as e:
        out.update(status="timeout", label=None, report=f"Stopped: {e}.")
    except (LLMError, extractor.ExtractionError) as e:
        out.update(status="error", label=None, report=f"Technical problem while reading the paper: {e}")
    out["timings"] = dict(timer.steps, total=round(time.monotonic() - timer.started, 3))
    return out
