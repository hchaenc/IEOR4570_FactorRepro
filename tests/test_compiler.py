"""C2 checks: confirmation gating, column resolution, approximation records."""

import pytest

from factorrepro.compatibility import check_compatibility
from factorrepro.compiler import CompilerError, compile_execution
from tests.loaders import load_cap, load_rules, load_spec
from factorrepro.schemas import Confirmation, compute_spec_hash


def _exact_path(fixture):
    spec, cap, rules = load_spec(fixture), load_cap(fixture), load_rules()
    diff = check_compatibility(spec, cap, rules)
    return spec, cap, rules, diff


def test_f1_compiles_with_zero_sum_legs():
    spec, cap, rules, diff = _exact_path("F1")
    execution = compile_execution(spec, cap, diff, None, rules)
    assert execution.label_target == "A"
    assert execution.table_name == "monthly_returns_value_weighted"
    assert abs(sum(l.signed_weight for l in execution.construction.legs)) < 1e-9
    assert execution.unit_conversion == "none"  # engine stays in percent
    assert execution.approximations == []
    assert execution.date_range.start == cap.coverage_start
    assert execution.confirmation.status == "not_required"


def test_f1_without_reference_series_targets_b():
    spec, cap, rules, diff = _exact_path("F1")
    cap.reference_series = None
    execution = compile_execution(spec, cap, diff, None, rules)
    assert execution.label_target == "B"


def test_approximation_requires_acceptance():
    spec, cap, rules, diff = _exact_path("F3")
    with pytest.raises(CompilerError):
        compile_execution(spec, cap, diff, None, rules)
    pending = Confirmation(status="pending", spec_hash=compute_spec_hash(spec))
    with pytest.raises(CompilerError):
        compile_execution(spec, cap, diff, pending, rules)


def test_stale_confirmation_is_refused():
    spec, cap, rules, diff = _exact_path("F3")
    stale = Confirmation(status="accepted", spec_hash="deadbeef")
    with pytest.raises(CompilerError, match="stale"):
        compile_execution(spec, cap, diff, stale, rules)


def test_accepted_approximation_compiles_with_records():
    spec, cap, rules, diff = _exact_path("F3")
    conf = Confirmation(status="accepted", spec_hash=compute_spec_hash(spec))
    execution = compile_execution(spec, cap, diff, conf, rules)
    assert execution.label_target == "C"
    assert len(execution.approximations) == 2
    assert {rec.field for rec in execution.approximations} == {"n_groups", "skip_months"}
    assert {l.column for l in execution.construction.legs} == {
        "Small High", "Big High", "Small Low", "Big Low",
    }


def test_needs_info_never_compiles():
    spec, cap, rules = load_spec("F2"), load_cap("F2"), load_rules()
    diff = check_compatibility(spec, cap, rules)
    with pytest.raises(CompilerError):
        compile_execution(spec, cap, diff, None, rules)


def test_unknown_column_is_refused_not_invented():
    spec, cap, rules, diff = _exact_path("F1")
    cap.columns = [c for c in cap.columns if c.name != "BIG Growth"]
    with pytest.raises(CompilerError):
        compile_execution(spec, cap, diff, None, rules)


def test_dataset_without_monthly_table_is_refused():
    spec, cap, rules, diff = _exact_path("F1")
    cap.tables_in_file = [t for t in cap.tables_in_file if "monthly" not in t.name.lower()]
    with pytest.raises(CompilerError):
        compile_execution(spec, cap, diff, None, rules)
