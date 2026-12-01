"""B -> C -> A on the real snapshot: the paper table is translated, matched against every candidate dataset,
compiled from A's presets, computed, and labelled by C's policy. Expected values are worked out by hand."""

import pytest
import yaml

from factorrepro import bridge, policy
from factorrepro.compatibility import load_rules
from factorrepro.compiler import plan_execution
from factorrepro.engine import capability, loader
from factorrepro.engine.execute import run_execution_spec
from factorrepro.engine.reference import DEFAULT_TOL_PCT
from factorrepro.research_spec import ResearchSpec
from factorrepro.schemas import Breakpoints, ExecutionSpec, Label, Rebalance, Verdict

from .fake_llm import field, momentum_fields

RULES = load_rules()


def _real() -> bool:
    try:
        return all(loader.dataset_info(d).get("provenance") for d in loader.list_datasets())
    except Exception:  # noqa: BLE001
        return False


real = pytest.mark.skipif(not _real(), reason="active snapshot not built yet")


def b_spec(**overrides) -> ResearchSpec:
    return ResearchSpec.model_validate({"paper_id": "p" * 16, "user_goal": "rebuild", **momentum_fields(**overrides)})


def value_fields() -> dict:
    return dict(
        factor_family=field("value", "stated", 2, "HML"),
        sort_variables=field(["size", "book_to_market"], "stated", 2, "size and book-to-market"),
        sort_shape=field("2x3", "stated", 2, "six portfolios"),
        breakpoints=field("NYSE median; NYSE 30th and 70th BE/ME percentiles", "stated", 2, "NYSE breakpoints"),
        formation_start_lag=field(None, "unknown"), formation_end_lag=field(None, "unknown"),
        rebalancing=field("annually at the end of June", "stated", 2, "formed in June"),
        holding_period_months=field(12, "inferred", 2, "held from July to June"),
        sample_start=field("1963-07", "stated", 2, "July 1963"), sample_end=field("1991-12", "stated", 2, "1991"),
    )


# ---------- bridge (no data needed) ----------

def test_shape_and_formation_translation():
    assert [bridge.n_groups_from_shape(s) for s in ("2x3", "1x10", "10", "5 x 5", "many", None)] == \
        [6, 10, 10, 25, None, None]
    assert bridge.formation(12, 2) == (11, 1)      # t-12..t-2: 11 months, skip 1
    assert bridge.formation(12, 1) == (12, 0)      # Jegadeesh-Titman: no skip
    assert bridge.formation(1, 1) == (1, 0)        # short-term reversal
    assert bridge.formation(2, 12) == (None, None)  # inconsistent -> unknown, not guessed


def test_sort_variable_translation():
    assert bridge.sort_variable(["size", "prior_return"], "2x3") == "size_then_prior_return"
    assert bridge.sort_variable(["prior_return"], "2x3") == "size_then_prior_return"  # 2x3 implies size
    assert bridge.sort_variable(["prior_return"], "1x10") == "prior_return"
    assert bridge.sort_variable(None, "2x3") is None


def test_text_fields_translation():
    assert bridge.breakpoints("NYSE median size; NYSE 30th/70th") == Breakpoints.NYSE
    assert bridge.breakpoints("all NYSE, AMEX and NASDAQ stocks") == Breakpoints.ALL_EXCHANGES
    assert bridge.breakpoints("terciles") is None
    assert bridge.rebalance("annually at the end of June") == Rebalance.ANNUAL
    assert bridge.rebalance("each month") == Rebalance.MONTHLY


def test_b_spec_becomes_c_spec():
    c, notes = bridge.to_c_spec(b_spec())
    d = c.definition
    assert c.target_method.value == "momentum" and c.frequency.value == "monthly" and notes == []
    assert (d.sort_variable, d.n_groups, d.breakpoints, d.weighting.value) == \
        ("size_then_prior_return", 6, Breakpoints.NYSE, "value_weighted")
    assert (d.formation_window_months, d.skip_months, d.rebalance_frequency) == (11, 1, Rebalance.MONTHLY)
    assert (c.sample_start, c.sample_end) == ("1963-07", "2020-12")


def test_tolerance_agrees_with_engine():
    assert RULES["reference_comparison"]["tolerance_bps"] == pytest.approx(DEFAULT_TOL_PCT * 100)


# ---------- capability and planning on the real snapshot ----------

@real
@pytest.mark.parametrize("preset", sorted({p for ps in RULES["presets_by_method"].values() for p in ps}))
def test_every_candidate_preset_has_a_capability(preset):
    cap = capability.preset_capability(preset)
    assert cap.units == "percent" and cap.coverage_end == "2026-09"
    assert (cap.reference_series is None) == preset.startswith("mom_decile")


@real
def test_reference_datasets_have_no_capability():
    with pytest.raises(capability.CapabilityError):
        capability.data_capability("ff3_factors_monthly")


@real
def test_momentum_paper_is_exact_on_the_2x3_data():
    p = plan_execution(b_spec())
    assert p["status"] == "exact" and p["label_target"] == "A" and not p["requires_confirmation"]
    assert p["execution"]["preset_id"] == "mom_2x3"
    assert (p["execution"]["start"], p["execution"]["end"]) == ("1963-07", "2020-12")
    assert [c["verdict"] for c in p["candidates"]] == ["exact", "not_feasible", "not_feasible"]


@real
def test_jegadeesh_titman_style_paper_picks_ew_deciles_as_approximation():
    p = plan_execution(b_spec(
        sort_variables=field(["prior_return"], "stated", 2, "ranked on past returns"),
        sort_shape=field("1x10", "stated", 2, "ten decile portfolios"),
        weighting=field("equal", "stated", 2, "equally weighted"),
        formation_start_lag=field(12, "stated", 2, "past 12 months"),
        formation_end_lag=field(1, "stated", 2, "past 12 months"),
        holding_period_months=field(6, "stated", 2, "held for six months"),
        sample_start=field("1965-01", "stated", 2, "1965"), sample_end=field("1989-12", "stated", 2, "1989")))
    assert p["status"] == "approximate" and p["requires_confirmation"] and p["label_target"] == "C"
    assert p["execution"]["preset_id"] == "mom_decile_ew"
    # the data re-forms portfolios monthly; JT hold each one for K=6 months (overlapping portfolios)
    assert {d["field"] for d in p["differences"] if d["severity"] == "approximation"} == \
        {"formation_window_months", "skip_months", "holding_months"}
    assert p["execution_spec"]["confirmation"]["status"] == "pending"


@real
def test_value_paper_is_exact_and_missing_breakpoints_asks_the_user():
    p = plan_execution(b_spec(**value_fields()))
    assert p["status"] == "exact" and p["execution"]["preset_id"] == "hml_2x3"
    q = plan_execution(b_spec(**dict(value_fields(), breakpoints=field(None, "unknown"))))
    assert q["status"] == "needs_information" and q["missing"] == ["breakpoints"] and q["execution"] is None


@real
def test_paper_sample_before_the_data_needs_confirmation():
    p = plan_execution(b_spec(**dict(value_fields(), sample_start=field("1926-01", "stated", 2, "1926"))))
    assert p["status"] == "approximate"
    (d,) = [d for d in p["differences"] if d["field"] == "sample_window"]
    assert d["severity"] == "approximation" and d["data"] == ["1926-07", "1991-12"]
    assert p["execution"]["start"] == "1926-07"


@real
def test_daily_or_unknown_family_never_compiles():
    assert plan_execution(b_spec(frequency=field("daily", "stated", 2, "daily")))["status"] == "unsupported"
    assert plan_execution(b_spec(factor_family=field("other", "stated", 2, "accruals")))["status"] == "unsupported"
    assert plan_execution(b_spec(factor_family=field(None, "unknown")))["missing"] == ["factor_family"]


# ---------- C's ExecutionSpec -> A's engine -> C's label ----------

@real
def test_execution_spec_runs_on_engine_and_gets_label_a():
    p = plan_execution(b_spec())
    ex = ExecutionSpec.model_validate(p["execution_spec"])
    outcome, payload = run_execution_spec(ex)
    assert outcome.success and outcome.reference_comparison.max_err_bps <= 2
    assert payload["validated"] and payload["metrics"]["n_months"] == 690  # 1963-07..2020-12
    label = policy.assign_label(Verdict.EXACT, outcome, RULES["reference_comparison"]["tolerance_bps"])
    assert label.label == Label.A


@real
def test_decile_spread_has_no_reference_so_label_b():
    p = plan_execution(b_spec(
        sort_variables=field(["prior_return"], "stated", 2, "deciles"), sort_shape=field("1x10", "stated", 2, "deciles")))
    assert p["status"] == "exact" and p["execution"]["preset_id"] == "mom_decile_vw" and p["label_target"] == "B"
    outcome, _ = run_execution_spec(ExecutionSpec.model_validate(p["execution_spec"]))
    assert outcome.success and outcome.reference_comparison is None
    assert policy.assign_label(Verdict.EXACT, outcome, 2.0).label == Label.B


@real
def test_bad_execution_spec_is_a_plan_failure_not_a_crash():
    ex = ExecutionSpec.model_validate(plan_execution(b_spec())["execution_spec"])
    bad = ex.model_copy(update={"date_range": ex.date_range.model_copy(update={"start": "1800-01"})})
    outcome, payload = run_execution_spec(bad)
    assert not outcome.success and "covers" in outcome.failure_reason and payload is None
    assert policy.assign_label(Verdict.EXACT, outcome, 2.0).label == Label.FAILURE
