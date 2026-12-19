"""Property-based and reference tests for clinsig.  Run: pytest -q"""
import math

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from clinsig import (
    CATEGORIES, bh_adjust, classify, newcombe_diff, nnt_text, ratio_measure, report, wilson,
)

counts = st.integers(min_value=20, max_value=20000).flatmap(
    lambda n: st.tuples(st.integers(0, n), st.just(n))
)


# ---------- reference values from the literature ----------
def test_newcombe_reference():
    # Newcombe 1998 (Stat Med 17:873), method 10 example: 56/70 vs 48/80
    d, lo, hi = newcombe_diff(56, 70, 48, 80)
    assert d == pytest.approx(0.2000, abs=1e-4)
    assert lo == pytest.approx(0.0524, abs=1e-4)
    assert hi == pytest.approx(0.3339, abs=1e-4)


def test_wilson_reference():
    lo, hi = wilson(81, 263)  # Newcombe 1998 single-proportion example
    assert lo == pytest.approx(0.2553, abs=1e-4)
    assert hi == pytest.approx(0.3662, abs=1e-4)


def test_bh_reference():
    p = [0.01, 0.04, 0.03, 0.005]
    assert bh_adjust(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])


# ---------- properties ----------
@given(counts, counts)
@settings(max_examples=400, deadline=None)
def test_ard_ci_contains_point(a, b):
    d, lo, hi = newcombe_diff(a[0], a[1], b[0], b[1])
    assert -1 <= lo <= d <= hi <= 1


@given(counts, counts)
@settings(max_examples=300, deadline=None)
def test_ratio_ci_contains_point(a, b):
    for k in ("RR", "OR"):
        est, lo, hi = ratio_measure(a[0], a[1], b[0], b[1], k)
        assert 0 < lo <= est <= hi


@given(st.floats(-100, 100), st.floats(-100, 100), st.floats(0.01, 50))
def test_classify_total_function(x, y, m):
    L, U = sorted((x, y))
    assert classify(L, U, m) in CATEGORIES


@given(counts, counts, st.floats(0.1, 20), st.sampled_from(["decrease", "increase"]))
@settings(max_examples=300, deadline=None)
def test_report_consistency(a, b, mcid, benefit):
    assume(a[0] + b[0] > 0)
    r = report("Mortality", "A", "B", a[0], a[1], b[0], b[1], mcid, "test", benefit=benefit)
    d, L, U = r.benefit_oriented_pp
    # benefit orientation flips sign for 'decrease' outcomes
    raw = r.ard_pp[0]
    assert d == pytest.approx(-raw if benefit == "decrease" else raw)
    # category matches CI position
    if r.category == "meaningful_benefit":
        assert L >= mcid
    if r.category == "meaningful_harm":
        assert U <= -mcid
    if r.category == "trivial":
        assert -mcid < L and U < mcid
    # significance flag matches CI vs zero
    assert r.statistically_significant == (not (L <= 0 <= U))
    assert "∞ to ∞" not in r.sentence


@given(st.floats(-0.5, 0.5), st.floats(-0.5, 0.5))
def test_nnt_altman_when_ci_crosses_zero(x, y):
    L, U = sorted((x, y))
    assume(L < 0 < U)
    t = nnt_text((L + U) / 2, L, U)
    assert "to ∞ to" in t and "NNTB" in t and "NNTH" in t


def test_trivial_but_significant_example():
    # huge database: 3.0% vs 3.2% mortality — significant, but inside a 1 pp MCID
    r = report("Mortality", "Lap", "Open", 3000, 100000, 3200, 100000, 1.0, "expert panel")
    assert r.category == "trivial" and r.statistically_significant
