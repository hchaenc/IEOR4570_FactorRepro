"""C1 checks: verdicts, unknown handling, severity mapping, aliases."""

from tests.loaders import load_cap, load_rules, load_spec
from factorrepro.compatibility import check_compatibility
from factorrepro.schemas import DiffSeverity, Verdict


def test_f1_exact():
    report = check_compatibility(load_spec("F1"), load_cap("F1"), load_rules())
    assert report.verdict == Verdict.EXACT
    assert report.diffs == []
    assert report.can_execute_without_confirmation


def test_f2_needs_info_questions_never_defaults():
    report = check_compatibility(load_spec("F2"), load_cap("F2"), load_rules())
    assert report.verdict == Verdict.NEEDS_INFO
    assert len(report.questions) >= 4
    assert not report.can_execute_without_confirmation
    assert report.proposed_approximation is None


def test_f3_approximation_required_lists_diffs():
    report = check_compatibility(load_spec("F3"), load_cap("F3"), load_rules())
    assert report.verdict == Verdict.APPROXIMATION_REQUIRED
    fields = {d.field for d in report.diffs}
    assert {"n_groups", "skip_months"} <= fields
    assert report.proposed_approximation


def test_daily_frequency_is_fatal():
    spec = load_spec("F1")
    spec.frequency = "daily"
    report = check_compatibility(spec, load_cap("F1"), load_rules())
    assert report.verdict == Verdict.NOT_FEASIBLE
    assert any(d.severity == DiffSeverity.FATAL for d in report.diffs)


def test_conflicting_sort_variable_is_fatal():
    spec = load_spec("F1")
    spec.definition.sort_variable = "accruals"
    report = check_compatibility(spec, load_cap("F1"), load_rules())
    assert report.verdict == Verdict.NOT_FEASIBLE
    assert any(d.field == "sort_variable" for d in report.diffs)


def test_alias_match_is_not_a_diff():
    spec = load_spec("F1")
    spec.definition.sort_variable = "size then book-to-market"
    report = check_compatibility(spec, load_cap("F1"), load_rules())
    assert report.verdict == Verdict.EXACT


def test_unknown_field_is_never_treated_as_match():
    spec = load_spec("F1")
    spec.definition.weighting = None  # unknown weighting must not pass as value_weighted
    report = check_compatibility(spec, load_cap("F1"), load_rules())
    assert report.verdict == Verdict.NEEDS_INFO
    assert any("weighting" in q for q in report.questions)
