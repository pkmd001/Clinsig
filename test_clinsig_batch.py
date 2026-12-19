"""Tests for the batch wrapper.  Run: pytest -q"""
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clinsig import bh_adjust, two_prop_p
from clinsig_batch import run_batch, to_markdown

BASE = dict(intervention="A", comparator="B", mcid_pp=1.0, mcid_source="panel", benefit="decrease")


def _df(rows):
    return pd.DataFrame([{**BASE, **r} for r in rows])


def test_template_runs():
    res = run_batch(pd.read_csv("outcomes_template.csv"))
    assert len(res) == 8
    assert res.sentence.str.len().min() > 100
    assert set(res.columns) >= {"q_value", "category", "sentence"}
    to_markdown(res)


def test_bh_within_families_only():
    rows = [dict(outcome=f"o{i}", x_int=100 + 10 * i, n_int=5000, x_cmp=100, n_cmp=5000,
                 family="F1" if i < 3 else "F2") for i in range(5)]
    res = run_batch(_df(rows))
    for f in ("F1", "F2"):
        sub = res[res.family == f]
        assert sub.q_value.tolist() == pytest.approx(bh_adjust(sub.p_value_used.tolist()))
        assert (sub.k_in_family == len(sub)).all()
        assert sub.sentence.str.contains(f"1 of {len(sub)} outcomes").all()


def test_no_family_column_means_one_family():
    rows = [dict(outcome=f"o{i}", x_int=100 + i, n_int=5000, x_cmp=100, n_cmp=5000) for i in range(4)]
    res = run_batch(_df(rows))
    assert (res.k_in_family == 4).all()


def test_user_p_value_overrides():
    res = run_batch(_df([dict(outcome="a", x_int=10, n_int=100, x_cmp=10, n_cmp=100, p_value=0.001),
                         dict(outcome="b", x_int=10, n_int=100, x_cmp=12, n_cmp=100)]))
    assert res.p_value_used[0] == 0.001
    assert res.p_value_used[1] == pytest.approx(two_prop_p(10, 100, 12, 100))


def test_single_outcome_has_no_multiplicity_line():
    res = run_batch(_df([dict(outcome="a", x_int=10, n_int=100, x_cmp=12, n_cmp=100)]))
    assert "Multiplicity" not in res.sentence[0]


def test_hr_override_displayed():
    res = run_batch(_df([dict(outcome="a", x_int=50, n_int=1000, x_cmp=70, n_cmp=1000,
                              hr=0.7, hr_lo=0.5, hr_hi=0.95)]))
    assert "HR as supplied 0.70 (95% CI 0.50 to 0.95)" in res.sentence[0]


def test_bad_counts_rejected():
    with pytest.raises(ValueError):
        run_batch(_df([dict(outcome="a", x_int=200, n_int=100, x_cmp=1, n_cmp=100)]))
    with pytest.raises(ValueError):
        run_batch(pd.DataFrame([{"outcome": "a"}]))


@given(st.lists(st.tuples(st.integers(1, 3000), st.integers(0, 300), st.integers(0, 300)),
                min_size=1, max_size=12))
@settings(max_examples=60, deadline=None)
def test_random_tables(rows):
    df = _df([dict(outcome=f"o{i}", n_int=n, x_int=min(a, n), n_cmp=n, x_cmp=min(b, n))
              for i, (n, a, b) in enumerate(rows)])
    res = run_batch(df)
    assert len(res) == len(df)
    if len(res) > 1:
        assert ((res.q_value >= res.p_value_used - 1e-12) & (res.q_value <= 1)).all()
    else:
        assert res.q_value.isna().all()   # no multiplicity adjustment for a single outcome
