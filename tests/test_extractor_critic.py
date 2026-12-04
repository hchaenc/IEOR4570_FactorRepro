"""Owner: B. Extractor (Generator) and Critic with a scripted model on the synthetic paper.

Gold answers are hand-written in tests/fake_llm.momentum_fields from reading the fixture pages, not
produced by the code under test.
"""

import pytest

from factorrepro import critic, extractor
from factorrepro.research_spec import ResearchSpec

from .fake_llm import FakeLLM, field, momentum_fields, submit

GOAL = "Rebuild the momentum factor exactly as the paper constructs it"


def test_extractor_reads_appendix_and_submits_verified_spec(paper):
    llm = FakeLLM({"extract": [{"action": "read_page", "page": 5}, submit(momentum_fields())]})
    res = extractor.extract(paper, GOAL, llm)
    s = res.spec
    assert s.factor_family.value == "momentum"
    assert (s.formation_start_lag.value, s.formation_end_lag.value) == (12, 2)
    assert s.direction.value == "high_minus_low" and s.weighting.value == "value"
    assert s.sort_variables.value == ["size", "prior_return"]
    assert res.evidence_problems == []
    assert all(e.verified for f in s.fields().values() for e in f.evidence)
    assert 5 in res.pages_read
    names = [t["name"] for t in res.tool_calls]
    assert names[0] == "seed_search" and "read_page" in names


def test_prompt_contains_page_text_not_title_lookup(paper):
    llm = FakeLLM({"extract": [submit(momentum_fields())]})
    extractor.extract(paper, GOAL, llm)
    _, system, user = llm.prompts[0]
    assert "=== PAGE 5 (appendix) ===" in user
    assert "Do not use what you remember" in system


def test_unstated_fields_stay_unknown(paper):
    f = momentum_fields()
    f["holding_period_months"] = field(None, "unknown")
    del f["breakpoints"]  # omitted entirely -> unknown, not a default
    llm = FakeLLM({"extract": [submit(f)]})
    s = extractor.extract(paper, GOAL, llm).spec
    assert s.holding_period_months.value is None and s.breakpoints.status == "unknown"
    assert set(s.unknown_fields()) == {"holding_period_months", "breakpoints"}


def test_invalid_output_gets_one_repair(paper):
    bad = momentum_fields(formation_start_lag=field("twelve", "stated", 5, "prior returns from month t-12 to t-2"))
    llm = FakeLLM({"extract": [submit(bad)], "extract_repair": [submit(momentum_fields())]})
    res = extractor.extract(paper, GOAL, llm)
    assert res.repaired and res.spec.formation_start_lag.value == 12
    assert llm.purposes() == ["extract", "extract_repair"]


def test_invalid_output_twice_is_a_technical_error(paper):
    bad = submit(momentum_fields(sample_start=field("summer 1963", "stated", 3, "from July 1963")))
    llm = FakeLLM({"extract": [bad], "extract_repair": [bad]})
    with pytest.raises(extractor.ExtractionError, match="validation twice"):
        extractor.extract(paper, GOAL, llm)


def test_unknown_field_name_is_rejected(paper):
    f = momentum_fields()
    f["leverage"] = field(2, "stated", 5, "held for one month")
    llm = FakeLLM({"extract": [submit(f)], "extract_repair": [submit(f)]})
    with pytest.raises(extractor.ExtractionError):
        extractor.extract(paper, GOAL, llm)


def test_fabricated_quote_is_flagged_and_downgraded(paper):
    f = momentum_fields(holding_period_months=field(3, "stated", 5, "portfolios are held for three months"))
    llm = FakeLLM({"extract": [submit(f)]})
    res = extractor.extract(paper, GOAL, llm)
    assert {"field": "holding_period_months", "problem": "quote not found on the cited page",
            "cited_pages": [5]} in res.evidence_problems
    down = extractor.enforce_evidence(res.spec)
    assert down == ["holding_period_months"] and res.spec.holding_period_months.value is None


def test_tool_budget_forces_submit(paper):
    llm = FakeLLM({"extract": [{"action": "search", "query": "x"}] * 3 + [submit(momentum_fields())]})
    res = extractor.extract(paper, GOAL, llm, max_tool_calls=2)
    assert res.spec.factor_family.value == "momentum"
    # third tool request was answered with "budget used up" instead of running a search
    assert sum(t["name"] == "search_pages" for t in res.tool_calls) == 2


def test_spec_rejects_bad_vocabulary_and_ranges():
    with pytest.raises(ValueError):
        ResearchSpec.model_validate({"paper_id": "p", "user_goal": "g",
                                     "direction": {"value": "sideways", "status": "stated"}})
    with pytest.raises(ValueError):
        ResearchSpec.model_validate({"paper_id": "p", "user_goal": "g",
                                     "formation_start_lag": {"value": -3, "status": "stated"}})
    s = ResearchSpec.model_validate({"paper_id": "p", "user_goal": "g",
                                     "weighting": {"value": "rank-weighted", "status": "stated"}})
    assert s.weighting.value == "other" and s.weighting.raw == "rank-weighted"


# ---------------- critic ----------------

def _extract(paper, fields):
    return extractor.extract(paper, GOAL, FakeLLM({"extract": [submit(fields)]}))


def test_critic_fixes_reversed_direction_once(paper):
    wrong = momentum_fields(direction=field("low_minus_high", "inferred", 5, "it buys winners and sells losers"))
    ext = _extract(paper, wrong)
    issue = {"field": "direction", "problem": "paper buys winners and sells losers",
             "suggested_value": "high_minus_low", "suggested_status": "inferred",
             "evidence": [{"page": 5, "quote": "it buys winners and sells losers"}]}
    # the revision also (wrongly) changes weighting; that change must be reverted
    revised = momentum_fields(weighting=field("equal", "stated", 5, "Portfolio returns are value-weighted"))
    llm = FakeLLM({"critic": [{"verdict": "revise", "issues": [issue]}], "revise": [submit(revised)]})
    rep = critic.review(paper, GOAL, ext, llm)
    assert any(r["field"] == "direction" for r in rep.rule_issues)   # rule check caught it too
    assert rep.revised and rep.spec_after.direction.value == "high_minus_low"
    assert rep.spec_after.weighting.value == "value" and rep.reverted_fields == ["weighting"]
    assert rep.changes == [{"field": "direction", "before": {"value": "low_minus_high", "status": "inferred"},
                            "after": {"value": "high_minus_low", "status": "inferred"}}]
    assert rep.spec_before.direction.value == "low_minus_high"
    assert llm.purposes().count("revise") == 1


def test_critic_ok_means_no_revision_and_no_change(paper):
    ext = _extract(paper, momentum_fields())
    llm = FakeLLM({"critic": [{"verdict": "ok", "issues": []}]})
    rep = critic.review(paper, GOAL, ext, llm)
    assert rep.verdict == "ok" and not rep.revised and rep.changes == []
    assert llm.purposes() == ["critic"]


def test_critic_issue_with_fake_quote_is_rejected(paper):
    ext = _extract(paper, momentum_fields())
    bogus = {"field": "holding_period_months", "problem": "held six months", "suggested_value": 6,
             "evidence": [{"page": 5, "quote": "portfolios are held for six months"}]}
    llm = FakeLLM({"critic": [{"verdict": "revise", "issues": [bogus]}]})
    rep = critic.review(paper, GOAL, ext, llm)
    assert rep.accepted_issues == [] and rep.rejected_issues[0]["rejected_because"].startswith("quote not found")
    assert not rep.revised and rep.spec_after.holding_period_months.value == 1


def test_critic_sees_paper_only(paper):
    ext = _extract(paper, momentum_fields())
    llm = FakeLLM({"critic": [{"verdict": "ok", "issues": []}]})
    critic.review(paper, GOAL, ext, llm)
    _, system, user = llm.prompts[0]
    for leak in ("ff_momentum", "ff3_factors", "reference", "mean_abs_error"):
        assert leak not in user
    assert "=== PAGE 5 (appendix) ===" in user


def test_rule_checks_window_and_momentum_without_window():
    s = ResearchSpec.model_validate({
        "paper_id": "p", "user_goal": "g",
        "factor_family": {"value": "momentum", "status": "stated", "evidence": [{"page": 1, "quote": "abc"}]},
        "formation_start_lag": {"value": 2, "status": "stated", "evidence": [{"page": 1, "quote": "abc"}]},
        "formation_end_lag": {"value": 12, "status": "stated", "evidence": [{"page": 1, "quote": "abc"}]}})
    probs = critic.rule_checks(s)
    assert any("start lag must be >= end lag" in p["problem"] for p in probs)
    s.formation_end_lag = s.formation_end_lag.model_copy(update={"value": None, "status": "unknown"})
    assert any(p["field"] == "formation_end_lag" for p in critic.rule_checks(s))


<<<<<<< HEAD
def _reversal_spec(goal: str, family: str, start: int, end: int) -> ResearchSpec:
    ev = {"status": "stated", "evidence": [{"page": 1, "quote": "abc"}]}
    return ResearchSpec.model_validate({
        "paper_id": "p", "user_goal": goal,
        "factor_family": {"value": family, **ev},
        "formation_start_lag": {"value": start, **ev}, "formation_end_lag": {"value": end, **ev}})


def test_rule_checks_family_must_match_goal():
    # a paper that builds ST-Rev, LT-Rev and Mom side by side; the goal asks for LT-Rev
    probs = critic.rule_checks(_reversal_spec("Rebuild the long-term reversal factor", "short_term_reversal", 1, 1))
    assert any(p["field"] == "factor_family" and "long_term_reversal" in p["problem"] for p in probs)
    ok = critic.rule_checks(_reversal_spec("Rebuild the long-term reversal factor", "long_term_reversal", 60, 13))
    assert ok == []
    # a goal naming no family (or several) gives no family issue
    assert not any(p["field"] == "factor_family"
                   for p in critic.rule_checks(_reversal_spec("rebuild it", "short_term_reversal", 1, 1)))


def test_rule_checks_reversal_window_contradicts_family():
    lt = critic.rule_checks(_reversal_spec("Rebuild the long-term reversal factor", "long_term_reversal", 1, 1))
    assert any(p["field"] == "formation_start_lag" for p in lt)
    st = critic.rule_checks(_reversal_spec("Rebuild the short-term reversal factor", "short_term_reversal", 60, 13))
    assert any(p["field"] == "formation_start_lag" for p in st)


def test_detect_counts_shared_noun_for_both_reversals():
    from factorrepro.detect import detect_factors
    from factorrepro.retrieval import PaperDocument
    text = ("Long-term, and short-term reversal factor is the average return on the two low prior return "
            "portfolios. The long-term reversal factor forecasts returns. The long-term reversal factor and "
            "the short-term reversal factor. Short-term reversal is weak; long-term reversal is not.")
    doc = PaperDocument(paper_id="x" * 16, source_name="x.pdf", title="x", pages=[text])
    got = {d["family"]: d["score"] for d in detect_factors(doc)}
    assert got["long_term_reversal"] == 4 and got["short_term_reversal"] == 3
=======
def test_critic_issue_kept_by_revision_is_reported(paper):
    # Critic flags weighting with a real quote; the revision keeps the original value. The report must say
    # which flagged field was kept instead of only "accepted issues=1; changes=0".
    ext = _extract(paper, momentum_fields())
    issue = {"field": "weighting", "problem": "check the weighting", "suggested_value": "equal",
             "evidence": [{"page": 5, "quote": "Portfolio returns are value-weighted"}]}
    llm = FakeLLM({"critic": [{"verdict": "revise", "issues": [issue]}], "revise": [submit(momentum_fields())]})
    rep = critic.review(paper, GOAL, ext, llm)
    assert len(rep.accepted_issues) == 1 and rep.changes == []
    assert rep.kept_fields == ["weighting"]
    assert rep.issue_outcomes[0]["outcome"] == "kept" and rep.issue_outcomes[0]["problem"] == "check the weighting"
    assert any("kept 1 flagged field" in n for n in rep.notes)
    assert rep.to_dict()["kept_fields"] == ["weighting"]


def test_critic_fix_is_reported_as_changed(paper):
    wrong = momentum_fields(direction=field("low_minus_high", "inferred", 5, "it buys winners and sells losers"))
    ext = _extract(paper, wrong)
    issue = {"field": "direction", "problem": "paper buys winners and sells losers",
             "evidence": [{"page": 5, "quote": "it buys winners and sells losers"}]}
    llm = FakeLLM({"critic": [{"verdict": "revise", "issues": [issue]}], "revise": [submit(momentum_fields())]})
    rep = critic.review(paper, GOAL, ext, llm)
    assert rep.kept_fields == [] and all(o["outcome"] == "changed" for o in rep.issue_outcomes)


def test_long_ambiguity_is_clipped_at_a_sentence():
    text = "First sentence about the sort order. " * 30
    out = extractor._clip(text, 600)
    assert len(out) <= 602 and out.endswith(". …")
    assert extractor._clip("short", 600) == "short"


def test_critic_items_that_restate_the_form_do_not_trigger_a_revision(paper):
    # A critic that "confirms" fields (suggested value == current value) must not cost a revise call.
    ext = _extract(paper, momentum_fields())
    w = ext.spec.weighting
    confirm = {"field": "weighting", "problem": "confirmed", "suggested_value": str(w.value).upper(),
               "suggested_status": w.status, "evidence": [{"page": 5, "quote": "Portfolio returns are value-weighted"}]}
    llm = FakeLLM({"critic": [{"verdict": "revise", "issues": [confirm]}]})
    rep = critic.review(paper, GOAL, ext, llm)
    assert llm.purposes() == ["critic"]                 # no revise call
    assert rep.verdict == "ok" and not rep.revised and rep.accepted_issues == []
    assert [c["field"] for c in rep.confirmed_issues] == ["weighting"]


def test_is_confirmation_compares_values_loosely():
    s = ResearchSpec.model_validate({
        "paper_id": "p", "user_goal": "g",
        "sort_variables": {"value": ["size", "profitability"], "status": "stated",
                           "evidence": [{"page": 1, "quote": "abc"}]},
        "holding_period_months": {"value": 12, "status": "inferred", "evidence": [{"page": 1, "quote": "abc"}]}})
    assert critic.is_confirmation({"field": "sort_variables", "suggested_value": "Profitability, size"}, s)
    assert critic.is_confirmation({"field": "holding_period_months", "suggested_value": "12"}, s)
    assert not critic.is_confirmation({"field": "holding_period_months", "suggested_value": 12,
                                       "suggested_status": "stated"}, s)   # status change is a real issue
    assert not critic.is_confirmation({"field": "holding_period_months", "suggested_value": 6}, s)
    assert not critic.is_confirmation({"field": "holding_period_months", "problem": "no suggestion"}, s)
>>>>>>> origin/main
