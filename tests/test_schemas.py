"""Schema gates: missing fields, bad types, weight sums, hash stability."""

import pytest
from pydantic import ValidationError

from tests.loaders import load_spec
from factorrepro.schemas import Construction, Leg, ResearchSpec, compute_spec_hash, is_unknown


def test_fixture_specs_validate():
    for name in ("F1", "F2", "F3", "F4"):
        spec = load_spec(name)
        assert spec.spec_id


def test_missing_required_field_is_rejected():
    data = {
        "source_paper": {"title": "t", "file": "f.pdf", "pages": [1]},
        "target_method": "value_hml",
        "definition": {"sort_variable": "bm", "n_groups": 6},
        "frequency": "monthly",
        # spec_id intentionally missing
    }
    with pytest.raises(ValidationError):
        ResearchSpec(**data)


def test_bad_type_is_rejected():
    data = {
        "spec_id": "T",
        "source_paper": {"title": "t", "file": "f.pdf", "pages": [1]},
        "target_method": "value_hml",
        "definition": {"sort_variable": "bm", "n_groups": "six"},
        "frequency": "monthly",
    }
    with pytest.raises(ValidationError):
        ResearchSpec(**data)


def test_leg_weights_must_sum_to_zero():
    with pytest.raises(ValidationError):
        Construction(
            fn_name="x",
            legs=[Leg(column="a", signed_weight=1.0), Leg(column="b", signed_weight=0.5)],
        )
    ok = Construction(
        fn_name="x",
        legs=[Leg(column="a", signed_weight=0.5), Leg(column="b", signed_weight=-0.5)],
    )
    assert abs(sum(l.signed_weight for l in ok.legs)) < 1e-9


def test_spec_hash_is_stable_and_content_bound():
    h1 = compute_spec_hash(load_spec("F1"))
    h2 = compute_spec_hash(load_spec("F1"))
    assert h1 == h2
    assert len(h1) == 64
    assert compute_spec_hash(load_spec("F3")) != h1


def test_unknown_markers():
    assert is_unknown(None)
    assert is_unknown("unknown")
    assert not is_unknown("NYSE")

