"""Owner: B. Call order and the hard stops: no computing without a plan the user approved, approvals
expire when the plan changes, numbers in the report come from the engine, technical errors stay technical.

Tests that compute real numbers need A's engine and data snapshot; they are skipped until those are merged.
"""

import pytest

from factorrepro import orchestrator as O
from factorrepro.llm import LLMError
from factorrepro.research_spec import ResearchSpec

from .fake_llm import FakeLLM, field, momentum_fields, submit

GOAL = "Rebuild the momentum factor exactly as the paper constructs it"


def _engine_ready() -> bool:
    try:
        from factorrepro.engine import constructions, loader
        loader.load_dataset("port6_size_prior12_2_vw_monthly")
        return hasattr(constructions, "spec_from_preset")
    except Exception:  # noqa: BLE001
        return False


needs_engine = pytest.mark.skipif(not _engine_ready(), reason="A's engine/data snapshot not merged yet")


def _spec(paper, **overrides) -> ResearchSpec:
    data = {"paper_id": paper.paper_id, "user_goal": GOAL, **momentum_fields(**overrides)}
    return ResearchSpec.model_validate(data)


@pytest.fixture
def no_compute(monkeypatch):
    def boom(_):
        raise AssertionError("engine must not be called")
    monkeypatch.setattr(O, "_engine_compute", boom)


def test_unknown_family_needs_information_and_never_computes(paper, no_compute):
    spec = _spec(paper, factor_family=field(None, "unknown"))
    plan = O.plan(spec)
    out = O.execute(spec, plan)
    assert plan["status"] == "needs_information" and out["status"] == "needs_information"
    assert out["label"] == "D" and out["payload"] is None


def test_daily_paper_is_unsupported(paper, no_compute):
    spec = _spec(paper, frequency=field("daily", "stated", 3, "We use monthly returns."))
    out = O.execute(spec, O.plan(spec))
    assert out["status"] == "unsupported"


def test_approximation_needs_matching_approval(paper, no_compute):
    spec = _spec(paper, weighting=field("equal", "stated", 5, "Portfolio returns are value-weighted"))
    plan = O.plan(spec)
    assert plan["status"] == "approximate" and plan["requires_confirmation"]
    assert any(d["field"] == "weighting" for d in plan["differences"])
    assert O.execute(spec, plan)["status"] == "needs_confirmation"
    assert O.execute(spec, plan, approval="not-the-hash")["status"] == "needs_confirmation"
    assert O.execute(spec, plan, approval="cancel")["status"] == "cancelled"


def test_changing_dates_or_spec_invalidates_approval(paper):
    spec = _spec(paper, weighting=field("equal", "stated", 5, "Portfolio returns are value-weighted"))
    h1 = O.plan(spec)["plan_hash"]
    assert O.plan(spec, start="1990-01")["plan_hash"] != h1
    spec2 = _spec(paper, weighting=field("value", "stated", 5, "Portfolio returns are value-weighted"),
                  holding_period_months=field(3, "stated", 5, "held for one month"))
    assert O.plan(spec2)["plan_hash"] != h1
    assert O.plan(spec)["plan_hash"] == h1  # same inputs, same token


def test_run_rejects_spec_from_another_paper(paper):
    spec = _spec(paper).model_dump()
    spec["paper_id"] = "f" * 16
    with pytest.raises(ValueError, match="different paper"):
        O.run(paper, GOAL, spec=spec)


def test_model_failure_is_reported_as_technical(paper, no_compute):
    llm = FakeLLM({"extract": [LLMError("Vertex AI quota exceeded")]})
    out = O.run(paper, GOAL, llm=llm)
    assert out["status"] == "error" and "Technical problem" in out["report"]


@needs_engine
def test_exact_momentum_end_to_end_with_reference(paper):
    llm = FakeLLM({"extract": [submit(momentum_fields())], "critic": [{"verdict": "ok", "issues": []}]})
    out = O.run(paper, GOAL, start="1990-01", end="2019-12", llm=llm)
    assert out["status"] == "completed" and out["plan"]["status"] == "exact"
    p = out["payload"]
    assert p["construction"]["construction_id"] == "mom_2x3"
    assert p["metrics"]["start"] == "1990-01" and p["metrics"]["end"] == "2019-12"
    assert p["reference"]["passed"] and out["label"] == "A"
    # report numbers are the engine's numbers
    assert f"{p['metrics']['mean_monthly']:.3f}%" in out["report"]
    agents = [t["agent"] for t in out["tool_calls"]]
    assert agents[0] == "Extractor" and "Critic" in agents and agents[-2:] == ["Compiler", "Engine"]
    assert set(out["timings"]) >= {"extract", "critic", "plan", "compute", "total"}


@needs_engine
def test_approved_approximation_runs_and_keeps_label(paper):
    spec = _spec(paper, weighting=field("equal", "stated", 5, "Portfolio returns are value-weighted"))
    plan = O.plan(spec, start="2000-01", end="2009-12")
    out = O.run(paper, GOAL, spec=spec.model_dump(), start="2000-01", end="2009-12", approval=plan["plan_hash"])
    assert out["status"] == "completed" and out["approximate"] and out["label"] == "C"
    assert "not the paper's own method" in out["report"]


@needs_engine
def test_resent_spec_with_new_dates_recomputes(paper):
    spec = _spec(paper).model_dump()
    a = O.run(paper, GOAL, spec=spec, start="1980-01", end="1989-12")
    b = O.run(paper, GOAL, spec=spec, start="2000-01", end="2009-12")
    assert a["payload"]["metrics"]["start"] == "1980-01" and b["payload"]["metrics"]["start"] == "2000-01"
    assert a["payload"]["metrics"]["mean_monthly"] != b["payload"]["metrics"]["mean_monthly"]


@needs_engine
def test_dates_outside_data_are_clipped_with_a_note(paper):
    out = O.run(paper, GOAL, spec=_spec(paper).model_dump(), start="1900-01", end="1950-12")
    assert out["status"] == "completed"
    assert "before the data" in out["report"]
