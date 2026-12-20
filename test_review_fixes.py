"""Tests added in response to external review (E-value, validation,
adjusted inputs, rounding, core statement)."""
import math

import pandas as pd
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from clinsig import e_value, report, report_adjusted, ratio_measure
from clinsig_batch import run_batch, to_markdown


# ---------- E-value ----------
def test_evalue_reviewer_example_is_one():
    # RR 1.20, 95% CI 0.90-1.60 contains the null -> CI E-value must be 1
    assert e_value(0.90, 1.60, 1.0) == 1.0


def test_evalue_reference_value():
    # VanderWeele & Ding: RR 3.9 -> E = 3.9 + sqrt(3.9*2.9) = 7.26
    assert e_value(3.9, 5.0, 1.0) == pytest.approx(3.9 + math.sqrt(3.9 * 2.9))


@given(st.floats(0.05, 20), st.floats(0.05, 20), st.floats(0.05, 20))
def test_evalue_contains_target_iff_one(a, b, t):
    lo, hi = sorted((a, b))
    e = e_value(lo, hi, t)
    assert e >= 1.0
    assert (e == 1.0) == (lo <= t <= hi)


@given(st.integers(20, 5000).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))),
       st.integers(20, 5000).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))))
@settings(max_examples=200, deadline=None)
def test_report_evalue_consistent_with_rr_ci(a, b):
    assume(a[0] + b[0] > 0)
    r = report("Death", "A", "B", a[0], a[1], b[0], b[1], 1.0, "t")
    _, lo, hi = ratio_measure(a[0], a[1], b[0], b[1], "RR")
    ev = float(r.sentence.split("E-value ")[1].split(":")[0])
    if lo <= 1 <= hi:
        assert ev == 1.0
    else:
        assert ev > 1.0


def test_no_mcid_evalue_in_output():
    r = report("Death", "A", "B", 50, 1000, 80, 1000, 1.0, "t")
    assert "to the MCID" not in r.sentence.split("E-value")[1].split(".")[0]


# ---------- input validation ----------
@pytest.mark.parametrize("args", [
    (5, 0, 5, 10), (11, 10, 1, 10), (-1, 10, 1, 10), (1.5, 10, 1, 10), (1, 10, 1, -5)])
def test_bad_counts_rejected(args):
    with pytest.raises(ValueError):
        report("Death", "A", "B", *args, 1.0, "t")


@pytest.mark.parametrize("mcid", [0, -1, float("nan"), float("inf")])
def test_bad_mcid_rejected(mcid):
    with pytest.raises(ValueError):
        report("Death", "A", "B", 5, 100, 6, 100, mcid, "t")


def test_bad_benefit_and_design_rejected():
    with pytest.raises(ValueError):
        report("Death", "A", "B", 5, 100, 6, 100, 1.0, "t", benefit="lower")
    with pytest.raises(ValueError):
        report("Death", "A", "B", 5, 100, 6, 100, 1.0, "t", design="rct")


# ---------- adjusted pathway ----------
def test_adjusted_matches_counts_when_given_same_ci():
    c = report("Death", "Fri", "Mon", 5455, 669184, 4152, 759969, 0.5, "illustrative")
    lo, hi = c.ard_pp[1], c.ard_pp[2]
    a = report_adjusted("Death", "Fri", "Mon", c.ard_pp[0], lo, hi, 0.5, "illustrative")
    assert a.category == c.category == "trivial"
    assert a.statistically_significant == c.statistically_significant


def test_adjusted_validation():
    with pytest.raises(ValueError):
        report_adjusted("Death", "A", "B", 1.0, 2.0, 3.0, 1.0, "t")   # estimate outside CI
    with pytest.raises(ValueError):
        report_adjusted("Death", "A", "B", 1.0, 0.5, 1.5, 1.0, "t", ratio=("RR", 1.2, 1.3, 1.5))


def test_adjusted_hr_evalue_and_label():
    r = report_adjusted("Death", "A", "B", -0.6, -1.1, -0.1, 0.5, "t",
                        estimation_method="propensity-score matching", ratio=("HR", 0.8, 0.7, 0.92))
    # HR is displayed but not used for an E-value (RR only)
    assert "propensity-score matching" in r.sentence and "adjusted HR 0.80" in r.sentence
    assert "E-value" not in r.sentence
    rr = report_adjusted("Death", "A", "B", -0.6, -1.1, -0.1, 0.5, "t", ratio=("RR", 0.8, 0.7, 0.92))
    assert "E-value" in rr.sentence


def test_batch_mixes_counts_and_adjusted_rows():
    df = pd.DataFrame([
        dict(outcome="Death", intervention="A", comparator="B", x_int=50, n_int=1000, x_cmp=80,
             n_cmp=1000, mcid_pp=1.0, mcid_source="t", benefit="decrease"),
        dict(outcome="Leak", intervention="A", comparator="B", adj_ard_pp=-0.4, adj_ci_lower_pp=-0.9,
             adj_ci_upper_pp=0.1, estimation_method="IPW", mcid_pp=1.0, mcid_source="t", benefit="decrease",
             p_value=0.11),
    ])
    res = run_batch(df)
    assert len(res) == 2 and "IPW" in res.sentence[1]
    df.loc[1, "p_value"] = float("nan")
    with pytest.raises(ValueError, match="model-derived p_value"):
        run_batch(df)


# ---------- rounding near the MCID ----------
def test_displayed_ci_never_rounds_onto_mcid():
    # upper limit 0.496 pp would print as 0.5 with 1 decimal, next to MCID 0.5
    r = report_adjusted("Death", "A", "B", 0.3, 0.104, 0.496, 0.5, "t", benefit="increase")
    assert r.category == "trivial"
    assert "0.496" in r.sentence or "0.50" not in r.sentence


# ---------- core statement ----------
def test_core_statement_is_short():
    r = report("30-day mortality", "Friday surgery", "Monday surgery", 5455, 669184, 4152, 759969,
               0.5, "illustrative", decimals=2)
    assert len(r.core_sentence.split()) <= 75
    assert "clinically trivial" in r.core_sentence


def test_observational_wording_is_associational():
    r = report("Death", "A", "B", 80, 1000, 50, 1000, 1.0, "t")
    assert "not necessarily causal" in r.sentence and "number needed" not in r.sentence
    t = report("Death", "A", "B", 80, 1000, 50, 1000, 1.0, "t", design="trial")
    assert "1 additional event per 34 patients" in t.sentence and "number needed to harm" not in t.sentence
    z = report("Death", "A", "B", 52, 1000, 50, 1000, 1.0, "t", design="trial")   # CI crosses 0: Altman notation
    assert "number needed" in z.sentence


# ---------- second external review ----------
def test_favorable_outcome_direction_words():
    r = report("Survival", "A", "B", 600, 1000, 500, 1000, 5.0, "t", benefit="increase", native_unit="survivors")
    assert "1 additional survivor per 10 patients" in r.sentence
    assert "100 more survivors per 1,000" in r.sentence
    h = report("Death", "A", "B", 600, 1000, 500, 1000, 5.0, "t", benefit="decrease", native_unit="deaths")
    assert "1 additional death per 10 patients" in h.sentence


@pytest.mark.parametrize("lo,hi,m,benefit,expected", [
    (0.23, 1.23, 0.23, "increase", "meaningful_benefit"),     # L == M exactly
    (-1.23, -0.23, 0.23, "increase", "meaningful_harm"),      # U == -M exactly
    (0.1, 0.7, 0.7, "increase", "inconclusive_benefit_possible"),  # U == M: benefit not excluded
    (-0.29, 0.29, 0.3, "decrease", "trivial"),
    (-0.3, 0.29, 0.3, "decrease", "inconclusive_benefit_possible"),  # raw L == -M -> benefit-oriented U == M
])
def test_exact_mcid_boundaries_adjusted(lo, hi, m, benefit, expected):
    r = report_adjusted("Outcome", "A", "B", (lo + hi) / 2, lo, hi, m, benefit=benefit)
    assert r.category == expected


def test_no_p_value_reconstructed_from_asymmetric_ci():
    r = report_adjusted("Death", "A", "B", 0.03, 0.01, 0.10, 1.0)
    assert r.p_value is None and r.statistically_significant
    assert "95% CI excludes 0" in r.core_sentence


def test_both_groups_zero_events_suppresses_rr_and_evalue():
    r = report("Death", "A", "B", 0, 100, 0, 10000, 1.0)
    assert "not estimable" in r.sentence and "E-value" not in r.sentence and "RR" not in r.sentence


def test_bh_rejects_invalid_p():
    from clinsig import bh_adjust
    for bad in ([-0.1, 0.5], [0.2, 1.5], [float("nan")]):
        with pytest.raises(ValueError):
            bh_adjust(bad)


def test_tiny_nonzero_ci_limits_format():
    r = report_adjusted("Death", "A", "B", 1e-12, 1e-13, 2e-12, 1.0)
    assert r.category == "trivial"


def test_limit_just_below_mcid_is_flagged():
    r = report_adjusted("Death", "A", "B", 0.3, 0.1, 0.49999999999, 0.5, benefit="increase")
    assert r.category == "trivial" and "just below 0.5" in r.sentence


def test_mcid_status_wording():
    r = report("Death", "Fri", "Mon", 5455, 669184, 4152, 759969, 0.5, "", mcid_status="illustrative")
    assert "illustrative MCID" in r.core_sentence and "prespecified MCID" not in r.core_sentence
    assert "unadjusted absolute risk difference" in r.core_sentence


# ---------- break-even threshold (supplementary, third review) ----------
from clinsig import breakeven_threshold


def test_breakeven_value_and_validation():
    assert breakeven_threshold(3.0) == 3.0
    assert breakeven_threshold(3.0, 2.0) == 6.0
    for bad in (0, -1, float("nan"), 101):
        with pytest.raises(ValueError):
            breakeven_threshold(bad)
    for w in (0, -1, float("inf")):
        with pytest.raises(ValueError):
            breakeven_threshold(1.0, w)


def test_breakeven_never_replaces_mcid():
    with pytest.raises(ValueError):
        report_adjusted("Stroke", "CEA", "Medical", -4.0, -6.5, -1.5, None, harm_pp=3.0)
    # reviewer's case: primary outcome worsened by 1 pp (0.5-1.5) with a 3% added harm.
    # Classification uses the supplied MCID only; the break-even note says no benefit.
    r = report_adjusted("Death", "A", "B", 1.0, 0.5, 1.5, 1.0, harm_pp=3.0)
    assert r.category == "meaningful_harm" or r.category.startswith("inconclusive")
    assert r.breakeven_status == "below" and "excludes any benefit" in r.sentence


def test_breakeven_status_categories():
    f = lambda lo, hi: report_adjusted("Stroke", "CEA", "Medical", (lo + hi) / 2, lo, hi, 2.0, harm_pp=3.0)
    assert f(-6.5, -3.2).breakeven_status == "exceeds"
    assert f(-6.5, -1.5).breakeven_status == "includes"
    assert f(-2.5, -0.5).breakeven_status == "below"
    r = f(-6.5, -3.2)
    assert r.mcid_below_breakeven and "below the break-even benefit threshold of 3" in r.core_sentence
    assert "not a validated MCID" in r.sentence and "does not establish net benefit" in r.sentence


def test_breakeven_above_100_is_infeasible():
    r = report_adjusted("Death", "A", "B", -5, -8, -2, 1.0, harm_pp=60, harm_weight=2)
    assert r.breakeven_status == "infeasible" and r.category == "meaningful_benefit"
    assert "maximum possible absolute risk reduction" in r.core_sentence


def test_breakeven_counts_path_weight_text():
    r = report("Death", "A", "B", 50, 1000, 80, 1000, 2.0, harm_pp=0.5, harm_weight=2)
    assert r.breakeven_pp == 1.0 and "assumed harm weight 2" in r.sentence
    assert "threshold (supplementary): 1 percentage point " in r.sentence


def test_batch_breakeven_and_validation():
    base = dict(outcome="Stroke", intervention="CEA", comparator="Medical",
                adj_ard_pp=-4.0, adj_ci_lower_pp=-6.5, adj_ci_upper_pp=-1.5,
                mcid_pp=2.0, mcid_source="", benefit="decrease", harm_pp=3.0)
    res = run_batch(pd.DataFrame([base]))
    assert res.breakeven_pp[0] == 3.0 and res.breakeven_status[0] == "includes"
    with pytest.raises(ValueError):
        run_batch(pd.DataFrame([dict(base, harm_weight=0)]))        # no silent default
    cnt = dict(outcome="Death", intervention="A", comparator="B", x_int=10, n_int=100, x_cmp=5,
               n_cmp=100, mcid_pp=1.0, mcid_source="", benefit="decrease", p_value=-0.1)
    with pytest.raises(ValueError, match="p_value"):
        run_batch(pd.DataFrame([cnt]))                                # single outcome still validated


# ---------- display precision (third review) ----------
def test_display_keeps_mcid_precision():
    r = report_adjusted("X", "A", "B", 0.73, 0.23, 1.23, 0.23, benefit="increase")
    assert r.category == "meaningful_benefit" and "95% CI 0.23 to 1.23" in r.core_sentence


@pytest.mark.parametrize("lo,hi,m", [(0.24, 1.3, 0.25), (0.26, 1.3, 0.25), (-0.249, 0.1, 0.25),
                                      (0.1, 0.4999, 0.5), (-1.04, -0.2, 1.05)])
def test_displayed_limits_on_correct_side_of_mcid(lo, hi, m):
    import re
    r = report_adjusted("X", "A", "B", (lo + hi) / 2, lo, hi, m)
    shown = re.search(r"95% CI (?:just (?:below|above) )?(-?[\d.e-]+) to (?:just (?:below|above) )?(-?[\d.e-]+)",
                      r.core_sentence)
    for true, txt in zip((lo, hi), shown.groups()):
        for mm in (m, -m):
            if true != mm:
                assert (float(txt) - mm) * (true - mm) > 0 or "just" in r.core_sentence


def test_tiny_nonzero_ci_uses_scientific_notation():
    r = report_adjusted("X", "A", "B", 5e-13, 1e-13, 2e-12, 1.0)
    assert "1.0e-13" in r.core_sentence and "(95% CI 0 to" not in r.core_sentence


# ---------- MCID from a threshold NNT ----------
from clinsig import mcid_from_nnt


def test_mcid_from_nnt_values_and_validation():
    assert mcid_from_nnt(50) == 2.0 and mcid_from_nnt(200) == 0.5 and mcid_from_nnt(1) == 100.0
    for bad in (0, 0.5, -10, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            mcid_from_nnt(bad)


def test_report_with_mcid_nnt():
    r = report_adjusted("Death", "A", "B", -3, -4.5, -2.2, None, "surgeon survey", mcid_nnt=50)
    assert r.mcid_pp == 2.0 and r.mcid_nnt == 50 and r.category == "meaningful_benefit"
    assert "±2 percentage points (threshold NNT 50; surgeon survey)" in r.core_sentence
    assert "threshold number needed to treat of 50 (100/50)" in r.sentence
    c = report("Death", "Fri", "Mon", 5455, 669184, 4152, 759969, None, mcid_nnt=200, mcid_status="illustrative")
    assert c.mcid_pp == 0.5 and c.category == "trivial"


def test_mcid_nnt_conflict_and_missing():
    with pytest.raises(ValueError, match="conflicts"):
        report_adjusted("Death", "A", "B", -3, -4.5, -2.2, 1.0, mcid_nnt=50)
    assert report_adjusted("Death", "A", "B", -3, -4.5, -2.2, 2.0, mcid_nnt=50).mcid_pp == 2.0
    with pytest.raises(ValueError, match="mcid_pp or mcid_nnt"):
        report_adjusted("Death", "A", "B", -3, -4.5, -2.2, None)


def test_batch_mcid_nnt_column():
    df = pd.DataFrame([dict(outcome="Death", intervention="A", comparator="B", adj_ard_pp=-3.0,
                            adj_ci_lower_pp=-4.5, adj_ci_upper_pp=-2.2, mcid_nnt=50, mcid_source="",
                            benefit="decrease")])
    res = run_batch(df)
    assert res.mcid_used_pp[0] == 2.0 and "threshold NNT 50" in res.core_sentence[0]
    assert "2" in to_markdown(res)


# ---------- tipping points ----------
import math
import re
from hypothesis import given, settings, strategies as st
from clinsig import tipping_points, classify


def test_tipping_points_demonstrations():
    k = report("30-day mortality", "Birthday", "other days", 145, 2064, 54824, 978812, 1.0, "")
    tp = k.tipping
    assert tp["meaningful_benefit_max_mcid"] is None
    assert math.isclose(tp["meaningful_harm_max_mcid"], 0.3985, abs_tol=1e-3)
    assert math.isclose(tp["trivial_above_mcid"], 2.609, abs_tol=1e-3)
    assert "harm for any MCID up to 0.39 percentage points (threshold NNT 251 or more)" in k.sentence
    assert "trivial for any MCID above 2.61 percentage points (threshold NNT below 39)" in k.sentence


def test_tipping_ci_including_zero():
    tp = tipping_points(-0.5, 1.2)
    assert tp["meaningful_benefit_max_mcid"] is None and tp["meaningful_harm_max_mcid"] is None
    assert tp["trivial_above_mcid"] == 1.2
    r = report_adjusted("X", "A", "B", 0.35, -1.2, 0.5, 1.0, benefit="increase")   # benefit-oriented -1.2..0.5
    assert "trivial for any MCID above 1.20" in r.sentence and "inconclusive for any smaller MCID" in r.sentence


@settings(max_examples=400, deadline=None)
@given(st.floats(-20, 20), st.floats(0, 20), st.floats(0.01, 25))
def test_tipping_matches_classification(lo, width, m):
    hi = lo + width
    tp = tipping_points(lo, hi)
    cat = classify(lo / 100, hi / 100, m / 100)
    ben = tp["meaningful_benefit_max_mcid"] is not None and m <= tp["meaningful_benefit_max_mcid"]
    harm = tp["meaningful_harm_max_mcid"] is not None and m <= tp["meaningful_harm_max_mcid"]
    triv = m > tp["trivial_above_mcid"]
    assert (cat == "meaningful_benefit") == ben
    assert (cat == "meaningful_harm") == harm
    assert (cat == "trivial") == triv


@settings(max_examples=200, deadline=None)
@given(st.floats(0.05, 10), st.floats(0.01, 10))
def test_displayed_tipping_values_are_conservative(lo, width):
    hi = lo + width
    r = report_adjusted("X", "A", "B", (lo + hi) / 2, lo, hi, 1.0, benefit="increase")
    s = r.sentence
    up = float(re.search(r"benefit for any MCID up to ([\d.]+)", s).group(1))
    above = float(re.search(r"trivial for any MCID above ([\d.]+)", s).group(1))
    nnt = int(re.search(r"threshold NNT ([\d,]+) or more", s).group(1).replace(",", ""))
    assert classify(lo / 100, hi / 100, up / 100) == "meaningful_benefit"
    assert classify(lo / 100, hi / 100, (100 / nnt) / 100) == "meaningful_benefit"
    assert above >= hi - 1e-9 and classify(lo / 100, hi / 100, (above + 1e-6) / 100) == "trivial"


def test_batch_tipping_columns():
    df = pd.DataFrame([dict(outcome="Death", intervention="A", comparator="B", adj_ard_pp=-3.0,
                            adj_ci_lower_pp=-4.5, adj_ci_upper_pp=-2.2, mcid_pp=2.0, mcid_source="",
                            benefit="decrease")])
    res = run_batch(df)
    assert math.isclose(res.tip_meaningful_max_mcid_pp[0], 2.2) and math.isclose(res.tip_trivial_above_mcid_pp[0], 4.5)


def test_estimate_type_label_for_trial_estimates():
    r = report_adjusted("Stroke at 5 years", "CEA", "deferral", -5.4, -7.8, -3.0, 4.0,
                        estimation_method="Kaplan-Meier 5-year risk", estimate_type="", design="trial")
    assert "; absolute risk difference (Kaplan-Meier 5-year risk) -5.4" in r.core_sentence
    assert "adjusted" not in r.core_sentence
    d = report_adjusted("Death", "A", "B", -1, -2, -0.5, 1.0)
    assert "adjusted absolute risk difference" in d.core_sentence


def test_single_threshold_term_no_nnh():
    for r in (report("Death", "A", "B", 145, 2064, 54824, 978812, 1.0, ""),
              report_adjusted("Stroke", "CEA", "Med", -5.4, -7.8, -3.0, 4.0, design="trial", native_unit="strokes")):
        assert "NNH" not in r.sentence and "number needed to harm" not in r.sentence
    s = report_adjusted("Stroke", "CEA", "Med", -5.4, -7.8, -3.0, 4.0, design="trial", native_unit="strokes").sentence
    assert "1 fewer stroke per 19 patients (95% CI 13 to 34)" in s


# ---------- threshold NNT in the core statement (1.6.0) ----------
def test_core_states_threshold_nnt():
    f = report("30-day mortality", "Friday", "Monday", 5455, 669184, 4152, 759969, 0.5, "", decimals=2)
    assert f.core_sentence.endswith("It would be clinically meaningful only for a threshold NNT of 414 or more.")
    k = report("Death", "A", "B", 145, 2064, 54824, 978812, 1.0, "")
    assert "only for a threshold NNT of 251 or more" in k.core_sentence
    m = report_adjusted("Stroke", "CEA", "Med", -7.2, -9.4, -5.0, 4.0, design="trial")
    assert "It would remain clinically meaningful for any threshold NNT of 20 or more." in m.core_sentence
    z = report_adjusted("Death", "A", "B", 0.2, -0.5, 0.9, 1.0)
    assert "could not be clinically meaningful at any threshold" in z.core_sentence
    assert "half and double" not in f.core_sentence


@settings(max_examples=300, deadline=None)
@given(st.floats(-20, 20), st.floats(0.01, 20), st.floats(0.05, 25))
def test_core_threshold_nnt_is_conservative(lo, width, m):
    hi = lo + width
    r = report_adjusted("X", "A", "B", (lo + hi) / 2, lo, hi, m, benefit="increase")
    s = r.core_sentence
    mt = re.search(r"threshold NNT of ([\d,]+) or more", s)
    if lo <= 0 <= hi:
        assert mt is None and "any threshold" in s
    elif mt is None:
        assert "above 10,000,000" in s
    else:
        n = int(mt.group(1).replace(",", ""))
        assert classify(lo / 100, hi / 100, (100 / n) / 100) in ("meaningful_benefit", "meaningful_harm")
