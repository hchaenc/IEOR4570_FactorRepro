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
    assert (cap.reference_series is None) == ("_decile_" in preset)  # decile spreads have no official series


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
def test_us_hml_matches_the_official_series():
    spec = b_spec(**dict(value_fields(), market=field("us", "stated", 2, "U.S. stocks")))
    p = plan_execution(spec)
    assert p["status"] == "exact" and p["execution"]["preset_id"] == "hml_2x3"
    outcome, payload = run_execution_spec(ExecutionSpec.model_validate(p["execution_spec"]))
    assert outcome.success and payload["validated"]


@real
@pytest.mark.parametrize("market,normalized", [
    ("international", "international"), ("developed", "developed"), ("emerging", "emerging"),
    ("other", "other"), ("Europe", "other"),
])
def test_non_us_hml_does_not_get_an_execution_plan(market, normalized):
    spec = b_spec(**dict(value_fields(), market=field(market, "stated", 2, market)))
    p = plan_execution(spec)
    assert p["status"] == "unsupported" and p["execution"] is None and p["execution_spec"] is None
    (diff,) = [d for d in p["differences"] if d["field"] == "market_universe"]
    assert (diff["paper"], diff["data"], diff["severity"]) == (normalized, "us", "blocking")
    assert "U.S. stocks only" in diff["detail"]


@real
def test_unknown_market_is_unverified_and_does_not_block_an_otherwise_exact_plan():
    spec = b_spec(**dict(value_fields(), market=field(None, "unknown")))
    p = plan_execution(spec)
    assert p["status"] == "exact" and p["execution"]["preset_id"] == "hml_2x3"
    (diff,) = [d for d in p["differences"] if d["field"] == "market_universe"]
    assert (diff["paper"], diff["data"], diff["severity"]) == (None, "us", "unverified")


@real
def test_reversed_hml_direction_asks_for_approval_and_keeps_the_official_sign():
    spec = b_spec(**dict(value_fields(), direction=field("low_minus_high", "stated", 2, "growth minus value")))
    p = plan_execution(spec)
    assert p["status"] == "approximate" and p["requires_confirmation"]
    assert p["execution"]["preset_id"] == "hml_2x3"  # still checked against the official HML
    (diff,) = [d for d in p["differences"] if d["field"] == "direction"]
    assert (diff["paper"], diff["data"], diff["severity"]) == ("low_minus_high", "high_minus_low", "approximation")
    assert "sign flipped" in diff["detail"]


@real
def test_hml_without_direction_still_uses_the_standard_preset():
    spec = b_spec(**dict(value_fields(), direction=field(None, "unknown")))
    p = plan_execution(spec)
    assert p["status"] == "exact" and p["execution"]["preset_id"] == "hml_2x3"


@real
def test_cma_low_minus_high_direction_matches():
    fields = dict(value_fields(), factor_family=field("investment", "stated", 2, "CMA"),
                  sort_variables=field(["size", "investment"], "stated", 2, "size and investment"),
                  direction=field("low_minus_high", "stated", 2, "conservative minus aggressive"))
    p = plan_execution(b_spec(**fields))
    assert p["status"] == "exact" and p["execution"]["preset_id"] == "cma_2x3"


@real
@pytest.mark.parametrize("family,first_lag,last_lag,preset", [
    ("short_term_reversal", 1, 1, "st_rev_2x3"), ("long_term_reversal", 60, 13, "lt_rev_2x3"),
])
def test_reversal_low_minus_high_direction_matches(family, first_lag, last_lag, preset):
    p = plan_execution(b_spec(
        factor_family=field(family, "stated", 2, "reversal"),
        formation_start_lag=field(first_lag, "stated", 2, "ranking start"),
        formation_end_lag=field(last_lag, "stated", 2, "ranking end"),
        direction=field("low_minus_high", "stated", 2, "losers minus winners"),
    ))
    assert p["status"] == "exact" and p["execution"]["preset_id"] == preset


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


@pytest.mark.parametrize("start,end,reason", [
    ("2000-13", None, "Start month"),
    (None, "2000-00", "End month"),
    ("2000-1", None, "valid YYYY-MM"),
    ("0000-01", None, "valid YYYY-MM"),
    ("2000-02", "2000-01", "after end month"),
])
def test_invalid_requested_dates_block_the_plan(start, end, reason):
    p = plan_execution(b_spec(**value_fields()), start=start, end=end)
    assert p["status"] == "unsupported" and p["execution"] is None and p["execution_spec"] is None
    (diff,) = p["differences"]
    assert (diff["field"], diff["severity"], diff["paper"]) == ("sample_window", "blocking", [start, end])
    assert reason in diff["detail"]


@real
def test_single_month_and_blank_overrides_keep_their_intended_windows():
    spec = b_spec(**value_fields())
    p = plan_execution(spec, start="1982-10", end="1982-10")
    assert p["status"] == "exact"
    assert (p["execution"]["start"], p["execution"]["end"]) == ("1982-10", "1982-10")
    defaults = plan_execution(spec, start="", end="")
    assert defaults["status"] == "exact"
    assert (defaults["execution"]["start"], defaults["execution"]["end"]) == ("1963-07", "1991-12")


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


@real
def test_ff1993_smb_is_exact_and_matches_the_official_series():
    spec = b_spec(**{**value_fields(), "factor_family": field("size", "stated", 2, "SMB"),
                     "direction": field("low_minus_high", "stated", 2, "small minus big")})
    p = plan_execution(spec)
    assert p["status"] == "exact" and p["execution"]["preset_id"] == "smb_2x3"
    outcome, payload = run_execution_spec(ExecutionSpec.model_validate(p["execution_spec"]))
    assert outcome.success and payload["validated"]
    assert outcome.reference_comparison.max_err_bps <= RULES["reference_comparison"]["tolerance_bps"]


@real
def test_smb_big_minus_small_direction_asks_for_approval():
    fields = dict(value_fields(), factor_family=field("size", "stated", 2, "SMB"),
                  direction=field("high_minus_low", "stated", 2, "big minus small"))
    p = plan_execution(b_spec(**fields))
    assert p["status"] == "approximate" and p["execution"]["preset_id"] == "smb_2x3"
    (diff,) = [d for d in p["differences"] if d["field"] == "direction"]
    assert (diff["paper"], diff["data"], diff["severity"]) == ("high_minus_low", "low_minus_high", "approximation")


@real
def test_high_minus_low_volatility_is_built_in_the_papers_direction():
    """Ang et al. (2006) report high minus low idiosyncratic volatility; the decile preset is low minus high.
    With no official series, the spread is built the paper's way instead of being refused."""
    from factorrepro.orchestrator import execute
    from factorrepro.engine import constructions

    spec = b_spec(factor_family=field("idiosyncratic_volatility", "stated", 2, "idiosyncratic volatility"),
                  sort_variables=field(["idiosyncratic_volatility"], "stated", 2, "sorted on idiosyncratic volatility"),
                  sort_shape=field("10", "stated", 2, "ten portfolios"),
                  breakpoints=field("NYSE deciles", "stated", 2, "NYSE decile breakpoints"),
                  formation_start_lag=field(None, "unknown"), formation_end_lag=field(None, "unknown"),
                  direction=field("high_minus_low", "stated", 2, "high minus low volatility"))
    p = plan_execution(spec)
    assert p["status"] != "unsupported" and p["execution"]["preset_id"] is None
    pid = p["execution"]["flipped_from"]
    (diff,) = [d for d in p["differences"] if d["field"] == "direction"]
    assert diff["severity"] == "unverified"
    base = {l.column: l.weight for l in constructions.spec_from_preset(pid).legs}
    assert {l["column"]: l["weight"] for l in p["execution"]["legs"]} == {c: -w for c, w in base.items()}
    if p["status"] == "exact":
        p["plan_hash"] = "h"
        r = execute(spec, p)
        std = constructions.compute_long_short(constructions.spec_from_preset(pid)).series
        assert r["label"] == "B"
        first = r["payload"]["series"][0]
        assert first["return"] == pytest.approx(-float(std[first["month"]]))


def one_way_fields(family: str, sort_var: str, weighting: str = "value", rebalancing: str = "annually in June",
                   holding: int = 12, direction: str = "low_minus_high") -> dict:
    return dict(
        factor_family=field(family, "stated", 2, "the anomaly"),
        sort_variables=field([sort_var], "stated", 2, "sorted into deciles"),
        sort_shape=field("10", "stated", 2, "ten portfolios"),
        breakpoints=field("NYSE decile breakpoints", "stated", 2, "NYSE breakpoints"),
        formation_start_lag=field(None, "unknown"), formation_end_lag=field(None, "unknown"),
        rebalancing=field(rebalancing, "stated", 2, "portfolios are formed"),
        holding_period_months=field(holding, "stated", 2, "held"),
        weighting=field(weighting, "stated", 2, "weighted returns"),
        direction=field(direction, "stated", 2, direction),
        sample_start=field("1963-07", "stated", 2, "July 1963"), sample_end=field("1991-12", "stated", 2, "1991"),
    )


@real
@pytest.mark.parametrize("family,sort_var,weighting,rebalancing,holding,preset", [
    ("accruals", "accruals", "equal", "annually in June", 12, "ac_decile_ew"),        # Sloan (1996) style
    ("net_issuance", "net_issuance", "value", "annually in June", 12, "ni_decile_vw"),
    ("low_beta", "beta", "value", "annually in June", 12, "beta_decile_vw"),
    ("low_volatility", "volatility", "value", "monthly", 1, "var_decile_vw"),
    ("idiosyncratic_volatility", "idiosyncratic_volatility", "value", "monthly", 1, "resvar_decile_vw"),
    ("earnings_yield", "earnings_to_price", "equal", "annually in June", 12, "ep_decile_ew"),
])
def test_new_one_way_factors_plan_exact_and_run_as_label_b(family, sort_var, weighting, rebalancing, holding, preset):
    direction = "high_minus_low" if family == "earnings_yield" else "low_minus_high"
    p = plan_execution(b_spec(**one_way_fields(family, sort_var, weighting, rebalancing, holding, direction)))
    assert p["status"] == "exact" and p["execution"]["preset_id"] == preset, (p["status"], p["differences"])
    assert p["label_target"] == "B"  # no official series to validate against
    outcome, payload = run_execution_spec(ExecutionSpec.model_validate(p["execution_spec"]))
    assert outcome.success and outcome.reference_comparison is None and payload["reference"] is None


@real
def test_quintile_paper_on_decile_data_needs_approval():
    f = one_way_fields("low_volatility", "volatility", "value", "monthly", 1)
    f["sort_shape"] = field("5", "stated", 2, "quintile portfolios")
    p = plan_execution(b_spec(**f))
    assert p["status"] == "approximate" and [d["field"] for d in p["differences"]] == ["n_groups"]
