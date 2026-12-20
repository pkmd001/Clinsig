"""
clinsig — standardized clinical-vs-statistical significance reporting
for binary outcomes in hypothesis-generating database studies.

Produces the group's standard results sentence from 2x2 counts, so the
numbers and the classification are never transcribed by hand.

Conventions
-----------
* ARD is reported as intervention minus comparator, in percentage points.
* `benefit` states which direction is good: "decrease" (mortality,
  complications) or "increase" (textbook outcome, survival).
* Internally every effect is turned into a *benefit-oriented* difference d:
  d > 0 always means the intervention is better.
* MCID (M) is a positive number in percentage points, applied symmetrically
  (±M) for benefit and harm.

Classification rule (benefit-oriented CI [L, U], MCID M > 0)
-------------------------------------------------------------
  meaningful benefit : L >= M
  meaningful harm    : U <= -M
  clinically trivial : -M < L and U < M
  inconclusive       : everything else, subdivided by which meaningful
                       effect(s) the CI still allows.
`verify_rule.py` proves with Z3 that, for every real L <= U and M > 0,
exactly one category applies. The proof runs on the same `_rule` function
used here, not a re-typed copy.
"""
from __future__ import annotations

__version__ = "1.6.0"

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from scipy.stats import norm

Z95 = norm.ppf(0.975)

CATEGORIES = (
    "meaningful_benefit",
    "meaningful_harm",
    "trivial",
    "inconclusive_benefit_possible",
    "inconclusive_harm_possible",
    "inconclusive_both_possible",
)

LABELS = {
    "meaningful_benefit": "a clinically meaningful benefit",
    "meaningful_harm": "a clinically meaningful harm",
    "trivial": "a clinically trivial difference",
    "inconclusive_benefit_possible": "an inconclusive result, with clinically meaningful benefit not excluded",
    "inconclusive_harm_possible": "an inconclusive result, with clinically meaningful harm not excluded",
    "inconclusive_both_possible": "an inconclusive result, with neither meaningful benefit nor meaningful harm excluded",
}

POSITION = {
    "meaningful_benefit": "entirely beyond the MCID in the direction of benefit",
    "meaningful_harm": "entirely beyond the MCID in the direction of harm",
    "trivial": "entirely within the ±MCID margin",
    "inconclusive_benefit_possible": "across the benefit MCID",
    "inconclusive_harm_possible": "across the harm MCID",
    "inconclusive_both_possible": "across both the benefit and harm MCIDs",
}


# --------------------------------------------------------------------------
# The decision rule — written once, generic over the boolean operators so the
# identical logic can be evaluated on floats (here) or proved in Z3.
# --------------------------------------------------------------------------
def _rule(L, U, M, And: Callable, Or: Callable, Not: Callable) -> dict:
    benefit = L >= M
    harm = U <= -M
    trivial = And(-M < L, U < M)
    other = And(Not(benefit), Not(harm), Not(trivial))
    ben_possible = U >= M
    harm_possible = L <= -M
    return {
        "meaningful_benefit": benefit,
        "meaningful_harm": harm,
        "trivial": trivial,
        "inconclusive_benefit_possible": And(other, ben_possible, Not(harm_possible)),
        "inconclusive_harm_possible": And(other, harm_possible, Not(ben_possible)),
        "inconclusive_both_possible": And(other, ben_possible, harm_possible),
    }


def _tipping_rule(L, U, M, And: Callable, Or: Callable, Not: Callable) -> dict:
    """The same categories written as conditions on the MCID (tipping points).
    Proved equivalent to `_rule` in verify_rule.py."""
    return {
        "meaningful_benefit": And(L > 0, M <= L),
        "meaningful_harm": And(U < 0, M <= -U),
        "trivial": And(M > -L, M > U),
    }


def tipping_points(lo_pp: float, hi_pp: float) -> dict:
    """MCIDs (and equivalent threshold NNTs, 100/MCID) at which the
    classification of a benefit-oriented 95% CI [lo_pp, hi_pp] changes.

    meaningful_benefit_max_mcid: meaningful benefit for any MCID <= this
        (None if the CI includes 0 or lies on the harm side); equivalently for
        any threshold NNT >= meaningful_benefit_min_nnt.
    meaningful_harm_max_mcid: meaningful harm for any MCID <= this; threshold
        NNT >= meaningful_harm_min_nnh (the threshold NNT applies in either direction).
    trivial_above_mcid: clinically trivial for any MCID > this; threshold
        NNT < trivial_below_nnt.
    Any MCID in between gives an inconclusive result."""
    if not (math.isfinite(lo_pp) and math.isfinite(hi_pp) and lo_pp <= hi_pp):
        raise ValueError("need finite lo_pp <= hi_pp")
    ben = lo_pp if lo_pp > 0 else None
    harm = -hi_pp if hi_pp < 0 else None
    triv = max(-lo_pp, hi_pp)
    inv = lambda m: (100.0 / m) if m and m > 0 else None
    return {"meaningful_benefit_max_mcid": ben, "meaningful_benefit_min_nnt": inv(ben),
            "meaningful_harm_max_mcid": harm, "meaningful_harm_min_nnh": inv(harm),
            "trivial_above_mcid": triv, "trivial_below_nnt": inv(triv)}


def _tipping_text(tp: dict, k: int) -> str:
    # Displayed bounds are rounded conservatively, so every displayed value
    # really falls in the stated category: "up to" limits are rounded down,
    # "above"/"below" limits are rounded toward the inconclusive band.
    k = max(k, 2)
    def m_down(x):
        f = math.floor(x * 10 ** k) / 10 ** k
        return _fmt(f, k) if f > 0 else f"{x:.1e}"
    def m_up(x):
        return _fmt(math.ceil(x * 10 ** k) / 10 ** k, k)
    def n_up(x):                      # "NNT x or more"
        return f"{math.ceil(x):,}"
    def n_below(x):                   # "NNT below x" (integers below x qualify)
        return f"{math.ceil(x):,}" if math.isfinite(x) and x <= 1e7 else "10,000,000"
    if tp["trivial_above_mcid"] <= 0:
        return ""
    t = tp["trivial_above_mcid"]
    if tp["meaningful_benefit_max_mcid"] is not None:
        b = tp["meaningful_benefit_max_mcid"]
        head = (f"a clinically meaningful benefit for any MCID up to {m_down(b)} percentage points "
                f"(threshold NNT {n_up(100 / b) if 100 / b <= 1e7 else 'above 10,000,000'}{' or more' if 100 / b <= 1e7 else ''}), ")
    elif tp["meaningful_harm_max_mcid"] is not None:
        h = tp["meaningful_harm_max_mcid"]
        head = (f"a clinically meaningful harm for any MCID up to {m_down(h)} percentage points "
                f"(threshold NNT {n_up(100 / h) if 100 / h <= 1e7 else 'above 10,000,000'}{' or more' if 100 / h <= 1e7 else ''}), ")
    else:
        head = ""
    mid = "inconclusive in between" if head else "inconclusive for any smaller MCID"
    return (f"Tipping points: the result would be {head}clinically trivial for any MCID above {m_up(t)} "
            f"percentage points (threshold NNT "
            f"below {n_below(100 / t)}), and {mid}.")


def _threshold_sentence(bL: float, bU: float, cat: str) -> str:
    """Core-statement sentence giving the threshold NNT at which the result is
    clinically meaningful (conservatively rounded up, so any NNT at or above the
    stated value gives a meaningful result)."""
    if bL > 0:
        x = 100 / bL if bL > 1e-5 else float("inf")
    elif bU < 0:
        x = 100 / -bU if -bU > 1e-5 else float("inf")
    else:
        return ("It could not be clinically meaningful at any threshold, "
                "because the 95% CI includes no difference.")
    if not math.isfinite(x) or x > 1e7:
        return "It would be clinically meaningful only for a threshold NNT above 10,000,000."
    n = math.ceil(x)
    if cat in ("meaningful_benefit", "meaningful_harm"):
        return f"It would remain clinically meaningful for any threshold NNT of {n:,} or more."
    return f"It would be clinically meaningful only for a threshold NNT of {n:,} or more."


def _and(*a):
    return all(a)


def _or(*a):
    return any(a)


def _not(a):
    return not a


def classify(L: float, U: float, M: float) -> str:
    """Classify a benefit-oriented CI [L, U] (pp) against MCID M (pp)."""
    if not (L <= U):
        raise ValueError("CI lower limit must not exceed upper limit")
    if not (M > 0):
        raise ValueError("MCID must be positive")
    hits = [k for k, v in _rule(L, U, M, _and, _or, _not).items() if v]
    assert len(hits) == 1, hits  # guaranteed by the Z3 proof
    return hits[0]


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def wilson(x: int, n: int, z: float = Z95) -> tuple[float, float]:
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe_diff(x1: int, n1: int, x2: int, n2: int, z: float = Z95):
    """Risk difference p1 - p2 with Newcombe hybrid-score CI (method 10).
    Behaves well with rare outcomes and zero cells, unlike the Wald interval."""
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1, z)
    l2, u2 = wilson(x2, n2, z)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, max(-1.0, lo), min(1.0, hi)


def ratio_measure(x1, n1, x2, n2, kind="RR", z=Z95):
    """RR (Katz log) or OR (Woolf) with Haldane 0.5 correction if any cell is 0."""
    a, b, c, d = x1, n1 - x1, x2, n2 - x2
    if 0 in (a, b, c, d):
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    if kind == "RR":
        est = (a / (a + b)) / (c / (c + d))
        se = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    elif kind == "OR":
        est = (a * d) / (b * c)
        se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    else:
        raise ValueError("kind must be 'RR' or 'OR' (pass an HR via ratio_override)")
    return est, math.exp(math.log(est) - z * se), math.exp(math.log(est) + z * se)


def two_prop_p(x1, n1, x2, n2) -> float:
    """Two-sided pooled z-test p-value (for BH adjustment across outcomes)."""
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return 2 * norm.sf(abs(x1 / n1 - x2 / n2) / se)


def bh_adjust(pvals: Sequence[float]) -> list[float]:
    """Benjamini–Hochberg q-values, returned in the input order."""
    for p in pvals:
        if not (isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1):
            raise ValueError(f"P values must be finite numbers between 0 and 1, got {p!r}")
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvals[i] * m / rank)
        q[i] = running
    return q


def _nnt(x: float) -> str:
    """NNT for a risk difference x (proportion), rounded up; '∞' if ~0."""
    if abs(x) < 1e-9:
        return "∞"
    return f"{math.ceil(1 / abs(x) - 1e-12):,}"


def nnt_text(d: float, L: float, U: float) -> str:
    """NNT with Altman's convention. d, L, U are benefit-oriented proportions."""
    head = "number needed to treat" if d > 0 else "number needed to harm" if d < 0 else "number needed to treat"
    point = "∞" if d == 0 else _nnt(d)
    if L > 0:
        ci = f"{_nnt(U)} to {_nnt(L)}"
    elif U < 0:
        ci = f"{_nnt(L)} to {_nnt(U)}"
    else:
        lo_b = f"NNTB {_nnt(U)}" if U > 0 else "NNTB ∞"
        hi_h = f"NNTH {_nnt(L)}" if L < 0 else "NNTH ∞"
        ci = f"{lo_b} to ∞ to {hi_h}"
    return f"{head} {point} (95% CI {ci})"


def e_value(rr_lo: float, rr_hi: float, rr_target: float = 1.0) -> float:
    """CI E-value (VanderWeele & Ding 2017): the minimum strength of association,
    on the risk-ratio scale, that an unmeasured confounder would need with both
    exposure and outcome to move the CI to rr_target. Returns 1.0 whenever the
    CI already contains the target. The whole CI is checked, so the result does
    not depend on which limit the caller passes."""
    if not (0 < rr_lo <= rr_hi):
        raise ValueError("risk-ratio CI limits must be positive with lower <= upper")
    if rr_lo <= rr_target <= rr_hi:
        return 1.0
    near = rr_lo if rr_lo > rr_target else rr_hi
    r = near / rr_target
    r = r if r >= 1 else 1 / r
    return r + math.sqrt(r * (r - 1))


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
@dataclass
class Report:
    sentence: str
    category: str
    ard_pp: tuple[float, float, float]
    benefit_oriented_pp: tuple[float, float, float]
    p_value: Optional[float]
    statistically_significant: bool
    core_sentence: str = ""
    mcid_pp: Optional[float] = None
    mcid_nnt: Optional[float] = None
    tipping: Optional[dict] = None
    breakeven_pp: Optional[float] = None
    breakeven_status: Optional[str] = None     # exceeds | includes | below | infeasible
    mcid_below_breakeven: Optional[bool] = None


def fmt_q(q: float) -> str:
    """'< 0.001' or '= 0.012' style for q/p values."""
    return "< 0.001" if q < 0.001 else f"= {q:.3f}"


def _fmt(x, nd=1):
    """Fixed decimals, adding up to 2 more if a nonzero value would print as 0;
    scientific notation if it still would."""
    for extra in range(3):
        t = f"{x:.{nd + extra}f}"
        if x == 0 or float(t) != 0:
            break
    if x != 0 and float(t) == 0:
        return f"{x:.1e}"
    return "0" if float(t) == 0 and x == 0 else t


def _decimals_of(x: float, cap: int = 6) -> int:
    """Decimal places needed to show x exactly (e.g., 0.23 -> 2), capped."""
    for k in range(cap + 1):
        if math.isclose(round(x, k), x, rel_tol=0, abs_tol=1e-12):
            return k
    return cap


def _ci_decimals(lo_pp: float, hi_pp: float, mcid_pp: float, nd: int) -> int:
    """Choose decimals for the CI so that the display never misplaces a limit
    relative to ±MCID: at least as many decimals as the MCID itself, and more
    (up to 6 extra) until each displayed limit lies on the same side of +MCID
    and -MCID as the true limit (or on it, only if the true limit is on it)."""
    def side(a, b):
        return 0 if math.isclose(a, b, rel_tol=0, abs_tol=1e-12) else (1 if a > b else -1)
    start = max(nd, _decimals_of(mcid_pp))
    for k in range(start, start + 7):
        if all(side(round(v, k), m) == side(v, m) for v in (lo_pp, hi_pp) for m in (mcid_pp, -mcid_pp)):
            return k
    return start + 6


def _fmt_limit(v_pp: float, mcid_pp: float, k: int) -> str:
    """Format a CI limit; if it still rounds onto ±MCID at maximum precision,
    say on which side of the margin it lies."""
    t = _fmt(v_pp, k)
    for m in (mcid_pp, -mcid_pp):
        if math.isclose(float(t), round(m, k), rel_tol=0, abs_tol=1e-12) and \
                not math.isclose(v_pp, m, rel_tol=0, abs_tol=1e-12):
            return f"{'just below' if v_pp < m else 'just above'} {t}"
    return t


def _check_counts(x_int, n_int, x_cmp, n_cmp):
    for name, v in (("x_int", x_int), ("n_int", n_int), ("x_cmp", x_cmp), ("n_cmp", n_cmp)):
        if isinstance(v, bool) or not (isinstance(v, int) or (isinstance(v, float) and v.is_integer())):
            raise ValueError(f"{name} must be a whole number, got {v!r}")
    if n_int <= 0 or n_cmp <= 0:
        raise ValueError("group sizes must be positive")
    if not (0 <= x_int <= n_int and 0 <= x_cmp <= n_cmp):
        raise ValueError("event counts must lie between 0 and the group size")


_MCID_STATUS = ("prespecified", "illustrative", "post hoc")


def breakeven_threshold(harm_pp: float, weight: float = 1.0) -> float:
    """Weighted break-even benefit threshold, in percentage points: the minimum
    absolute benefit needed to offset an added absolute risk of harm `harm_pp`
    (incremental risk vs the comparator, over the same time horizon) when one
    harm is weighted `weight` times one avoided event (1.0 = 1:1).

    It is a reference for MCID selection under an assumed weighting, not a
    validated MCID and not a determination of net clinical benefit. It is never
    used as the symmetric ±MCID: it says how much benefit offsets the harm, not
    how much worsening of the primary outcome is acceptable."""
    if isinstance(harm_pp, bool) or not (isinstance(harm_pp, (int, float)) and math.isfinite(harm_pp)
                                         and 0 < harm_pp <= 100):
        raise ValueError("harm_pp must be an added absolute risk of harm in percentage points, >0 and <=100")
    if isinstance(weight, bool) or not (isinstance(weight, (int, float)) and math.isfinite(weight) and weight > 0):
        raise ValueError("harm weight must be a positive, finite number")
    return weight * harm_pp


def mcid_from_nnt(nnt: float) -> float:
    """MCID in percentage points from a threshold number needed to treat:
    MCID = 100 / NNT (e.g., NNT 50 -> 2 points). Use the threshold NNT judged
    clinically worthwhile for the stated time horizon, not a study's observed NNT."""
    if isinstance(nnt, bool) or not (isinstance(nnt, (int, float)) and math.isfinite(nnt) and nnt >= 1):
        raise ValueError("threshold NNT must be a finite number >= 1")
    return 100.0 / nnt


def _resolve_mcid(mcid_pp, mcid_nnt):
    if mcid_nnt is None:
        if mcid_pp is None:
            raise ValueError("supply mcid_pp or mcid_nnt")
        return mcid_pp
    m = mcid_from_nnt(mcid_nnt)
    if mcid_pp is not None and not math.isclose(mcid_pp, m, rel_tol=1e-9):
        raise ValueError(f"mcid_pp ({mcid_pp}) conflicts with mcid_nnt ({mcid_nnt} -> {m:g} points); supply one")
    return m


def _breakeven(harm_pp, harm_weight):
    return breakeven_threshold(harm_pp, harm_weight) if harm_pp is not None else None


def _check_common(mcid_pp, benefit, decimals, mcid_status, design):
    if benefit not in ("decrease", "increase"):
        raise ValueError("benefit must be 'decrease' or 'increase'")
    if not (isinstance(mcid_pp, (int, float)) and math.isfinite(mcid_pp) and mcid_pp > 0):
        raise ValueError("mcid_pp must be a positive, finite number of percentage points")
    if not (isinstance(decimals, int) and 0 <= decimals <= 4):
        raise ValueError("decimals must be an integer from 0 to 4")
    if mcid_status not in _MCID_STATUS:
        raise ValueError(f"mcid_status must be one of {_MCID_STATUS}")
    if design not in _DESIGNS:
        raise ValueError(f"design must be one of {_DESIGNS}")


def _nnt_key(t: str) -> float:
    return math.inf if t == "∞" else float(t.replace(",", ""))


def _effect_text(raw_d, raw_lo, raw_hi, bd, bL, bU, design, unit1):
    """Patients per additional / avoided event. Direction words come from the
    RAW difference (more or fewer events), never from the benefit orientation."""
    if raw_d == 0 or raw_lo <= 0 <= raw_hi:
        return nnt_text(bd, bL, bU) if design == "trial" else "association equivalent to " + nnt_text(bd, bL, bU)
    n = _nnt(raw_d)
    a, b = sorted((_nnt(raw_lo), _nnt(raw_hi)), key=_nnt_key)
    word = "additional" if raw_d > 0 else "fewer"
    return f"1 {word} {unit1} per {n} patients (95% CI {a} to {b})"


def _compose(*, outcome, intervention, comparator, p_i, p_c, d_pp, lo_pp, hi_pp, adjusted,
             estimation_method, ratio_txt, rr_ci, pv, mcid_pp, mcid_source, mcid_status,
             benefit, design, native_unit, annual_volume, k_outcomes, q_value,
             spec_stable, negative_control, replication, decimals,
             breakeven=None, harm_pp=None, harm_weight=1.0, harm_label="", mcid_nnt=None,
             estimate_type="adjusted"):
    """All effect inputs are in PERCENTAGE POINTS, so classification sees the
    numbers exactly as supplied (no unit round trip)."""
    sign = -1 if benefit == "decrease" else 1
    bd, bL, bU = sign * d_pp, *sorted((sign * lo_pp, sign * hi_pp))
    cat = classify(bL, bU, mcid_pp)
    sig = not (lo_pp <= 0 <= hi_pp)
    nd = decimals
    k = _ci_decimals(lo_pp, hi_pp, mcid_pp, nd)
    lo_t, hi_t = _fmt_limit(lo_pp, mcid_pp, k), _fmt_limit(hi_pp, mcid_pp, k)

    rates = (f"{intervention} {_fmt(100*p_i, nd)}% vs {comparator} {_fmt(100*p_c, nd)}%"
             if p_i is not None and p_c is not None else f"{intervention} vs {comparator}")
    if adjusted:
        base = f"{estimate_type} absolute risk difference" if estimate_type else "absolute risk difference"
        lab = f"{base} ({estimation_method})" if estimation_method else base
    else:
        lab = "unadjusted absolute risk difference"
    ard = f"{lab} {_fmt(d_pp, k)} percentage points (95% CI {lo_t} to {hi_t})"
    unit = "percentage point" if mcid_pp == 1 else "percentage points"
    article = "an" if mcid_status == "illustrative" else "a"
    paren = "; ".join(p for p in ((f"threshold NNT {mcid_nnt:g}" if mcid_nnt is not None else ""), mcid_source) if p)
    mcid_core = f"{article} {mcid_status} MCID of ±{mcid_pp:g} {unit}" + (f" ({paren})" if paren else "")
    better = f"{'lower' if benefit == 'decrease' else 'higher'} {outcome[0].lower() + outcome[1:]} is better"
    multi = bool(k_outcomes and k_outcomes > 1)
    base_sig = "statistically significant (95% CI excludes 0)" if sig else "not statistically significant (95% CI includes 0)"
    if sig and multi:
        base_sig = "statistically significant before adjustment for multiple outcomes (95% CI excludes 0)"
    alt = {f: classify(bL, bU, mcid_pp * f) for f in (0.5, 2)}
    stable = all(v == cat for v in alt.values())
    word = {0.5: "half", 2: "double"}

    core = [f"{outcome}: {rates}; {ard}" + (f"; {ratio_txt}" if ratio_txt else "") + "."]
    core.append(f"With {mcid_core}, the difference was {base_sig} and {CORE_LABELS[cat]}.")
    core.append(_threshold_sentence(bL, bU, cat))
    below = be_status = None
    if breakeven is not None:
        below = mcid_pp < breakeven and not math.isclose(mcid_pp, breakeven)
        if breakeven > 100:
            be_status = "infeasible"
        elif bL >= breakeven:
            be_status = "exceeds"
        elif bU < breakeven:
            be_status = "below"
        else:
            be_status = "includes"
        if be_status == "infeasible":
            core.append(f"The break-even benefit threshold ({breakeven:g} percentage points) exceeded the "
                        "maximum possible absolute risk reduction.")
        elif below:
            core.append(f"The MCID was below the break-even benefit threshold of {breakeven:g} percentage "
                        f"{'point' if breakeven == 1 else 'points'}.")
    core_sentence = " ".join(core)

    unit1 = native_unit[:-1] if native_unit.endswith("s") else native_unit
    parts = [f"{outcome}: {rates}.", ard[0].upper() + ard[1:] + ";",
             _effect_text(d_pp / 100, lo_pp / 100, hi_pp / 100, bd / 100, bL / 100, bU / 100, design, unit1) + (";" if ratio_txt else ".")]
    if ratio_txt:
        parts.append(ratio_txt + ".")
    nnt_txt = (f", derived from a threshold number needed to treat of {mcid_nnt:g} (100/{mcid_nnt:g})"
               if mcid_nnt is not None else "")
    parts.append(f"MCID: ±{mcid_pp:g} {unit}, {mcid_status}{nnt_txt}" + (f" ({mcid_source})" if mcid_source else "") + f"; {better}.")
    if breakeven is not None:
        hl = f"{harm_label} " if harm_label else ""
        bu = "point" if breakeven == 1 else "points"
        parts.append(f"Weighted break-even benefit threshold (supplementary): {breakeven:g} percentage {bu} "
                     f"(incremental {hl}risk of {harm_pp:g} {'point' if harm_pp == 1 else 'points'} vs the comparator"
                     f" × assumed harm weight {harm_weight:g}), the minimum benefit needed to offset the specified harm"
                     " under that weighting; it is a reference for MCID selection, not a validated MCID, and reaching it"
                     " does not establish net benefit.")
        parts.append({
            "infeasible": "The break-even benefit exceeds the maximum possible absolute risk reduction "
                          "(100 percentage points), so no benefit in this outcome can offset the specified harm.",
            "exceeds": "The entire 95% CI of the benefit lies at or above the break-even threshold.",
            "includes": "The 95% CI of the benefit includes the break-even threshold, so whether the benefit "
                        "offsets the specified harm is uncertain.",
            "below": ("The 95% CI excludes any benefit in this outcome, so nothing offsets the specified harm."
                      if bU < 0 else
                      "The entire 95% CI of the benefit lies below the break-even threshold, so the benefit does "
                      "not offset the specified harm."),
        }[be_status])
        if below and be_status != "infeasible":
            parts.append("The MCID is below the break-even threshold, so a result classified as a meaningful "
                         "benefit may not offset the added harm.")
    parts.append(f"The 95% CI falls {POSITION[cat]}, indicating {LABELS[cat]}; the difference is {base_sig}.")
    if stable:
        parts.append("The classification is unchanged at half or double the MCID.")
    else:
        changed = "; at ".join(f"{word[f]} the MCID it becomes {LABELS[v]}" for f, v in alt.items() if v != cat)
        parts.append(f"At {changed}.")
    tp = tipping_points(bL, bU)
    tt = _tipping_text(tp, k)
    if tt:
        parts.append(tt)
    if multi:
        qt = f"; Benjamini-Hochberg q {fmt_q(q_value)}" if q_value is not None else ""
        parts.append(f"Multiplicity: 1 of {k_outcomes} outcomes tested{qt}.")
    if spec_stable:
        parts.append(f"Robustness (supplied by the investigator): classification held in "
                     f"{spec_stable[0]} of {spec_stable[1]} analytic specifications.")
    if rr_ci is not None:
        parts.append(f"E-value {e_value(*rr_ci, 1.0):.2f}: the minimum risk ratio an unmeasured "
                     f"confounder would need with both exposure and outcome to move the CI to no effect.")
    if negative_control:
        nc, ncd, nlo, nhi = negative_control
        parts.append(f"Negative-control outcome ({nc}): absolute risk difference {_fmt(ncd, nd)} percentage "
                     f"points (95% CI {_fmt(nlo, nd)} to {_fmt(nhi, nd)}).")

    def per1k(x_pp):
        v = round(x_pp * 10)
        return "0" if v == 0 else f"{abs(v)} {'fewer' if v < 0 else 'more'}"
    eq = f"Equivalent to {per1k(d_pp)} {unit1 if abs(round(d_pp * 10)) == 1 else native_unit} per 1,000 patients (95% CI {per1k(lo_pp)} to {per1k(hi_pp)})"
    if annual_volume:
        yr = round(d_pp / 100 * annual_volume)
        eq += (f", or about {abs(yr)} {'fewer' if yr < 0 else 'more'} {unit1 if abs(yr) == 1 else native_unit} per year at an "
               f"annual volume of {annual_volume:,} if the observed difference applied"
               if yr else f", or fewer than 1 per year at an annual volume of {annual_volume:,}")
    parts.append(eq + ".")
    if mcid_status != "prespecified":
        parts.append(f"The MCID was {mcid_status}, not prespecified.")
    if design == "observational":
        parts.append("These are associations, not necessarily causal effects; this finding is hypothesis-generating"
                     + (f"; {replication}." if replication else "."))
    elif replication:
        parts.append(f"Replication: {replication}.")

    return Report(sentence=" ".join(parts), category=cat, ard_pp=(d_pp, lo_pp, hi_pp),
                  benefit_oriented_pp=(bd, bL, bU), p_value=pv,
                  statistically_significant=sig, core_sentence=core_sentence,
                  mcid_pp=mcid_pp, mcid_nnt=mcid_nnt, tipping=tp, breakeven_pp=breakeven, breakeven_status=be_status,
                  mcid_below_breakeven=below)


CORE_LABELS = {
    "meaningful_benefit": "clinically meaningful (benefit)",
    "meaningful_harm": "clinically meaningful (harm)",
    "trivial": "clinically trivial",
    "inconclusive_benefit_possible": "inconclusive (meaningful benefit not excluded)",
    "inconclusive_harm_possible": "inconclusive (meaningful harm not excluded)",
    "inconclusive_both_possible": "inconclusive (meaningful benefit and harm not excluded)",
}

_DESIGNS = ("observational", "trial")


def report(
    outcome: str, intervention: str, comparator: str,
    x_int: int, n_int: int, x_cmp: int, n_cmp: int,
    mcid_pp: Optional[float], mcid_source: str = "",
    benefit: str = "decrease",
    ratio: str = "RR",
    ratio_override: Optional[tuple[str, float, float, float]] = None,
    native_unit: str = "events",
    annual_volume: Optional[int] = None,
    k_outcomes: Optional[int] = None,
    q_value: Optional[float] = None,
    spec_stable: Optional[tuple[int, int]] = None,
    negative_control: Optional[tuple[str, float, float, float]] = None,
    replication: Optional[str] = None,
    decimals: int = 1,
    design: str = "observational",
    mcid_status: str = "prespecified",
    harm_pp: Optional[float] = None,
    harm_weight: float = 1.0,
    harm_label: str = "",
    mcid_nnt: Optional[float] = None,
) -> Report:
    """Statement from unadjusted 2 x 2 counts (independent groups). A ratio
    passed in ratio_override is displayed as supplied (e.g. an adjusted HR) and
    labelled as such; the E-value always uses the unadjusted RR from the counts.
    When both groups have zero events, the RR and E-value are suppressed."""
    _check_counts(x_int, n_int, x_cmp, n_cmp)
    mcid_pp = _resolve_mcid(mcid_pp, mcid_nnt)
    be = _breakeven(harm_pp, harm_weight)
    _check_common(mcid_pp, benefit, decimals, mcid_status, design)
    x_int, n_int, x_cmp, n_cmp = int(x_int), int(n_int), int(x_cmp), int(n_cmp)
    d, lo, hi = newcombe_diff(x_int, n_int, x_cmp, n_cmp)
    both_zero = x_int == 0 and x_cmp == 0
    if ratio_override:
        name, est, rlo, rhi = ratio_override
        ratio_txt = f"{name} as supplied {est:.2f} (95% CI {rlo:.2f} to {rhi:.2f})"
    elif both_zero:
        ratio_txt = "relative effect not estimable (no events in either group)"
    else:
        est, rlo, rhi = ratio_measure(x_int, n_int, x_cmp, n_cmp, ratio)
        ratio_txt = f"{ratio} {est:.2f} (95% CI {rlo:.2f} to {rhi:.2f})"
    rr_ci = None if both_zero else ratio_measure(x_int, n_int, x_cmp, n_cmp, "RR")[1:]
    return _compose(outcome=outcome, intervention=intervention, comparator=comparator,
                    p_i=x_int / n_int, p_c=x_cmp / n_cmp, d_pp=100 * d, lo_pp=100 * lo, hi_pp=100 * hi,
                    adjusted=False, estimation_method=None, ratio_txt=ratio_txt, rr_ci=rr_ci,
                    pv=two_prop_p(x_int, n_int, x_cmp, n_cmp), mcid_pp=mcid_pp,
                    mcid_source=mcid_source, mcid_status=mcid_status, benefit=benefit, design=design,
                    native_unit=native_unit, annual_volume=annual_volume,
                    k_outcomes=k_outcomes, q_value=q_value, spec_stable=spec_stable,
                    negative_control=negative_control, replication=replication, decimals=decimals,
                    breakeven=be, harm_pp=harm_pp, harm_weight=harm_weight, harm_label=harm_label,
                    mcid_nnt=mcid_nnt)


def report_adjusted(
    outcome: str, intervention: str, comparator: str,
    ard_pp: float, ci_lower_pp: float, ci_upper_pp: float,
    mcid_pp: Optional[float], mcid_source: str = "",
    benefit: str = "decrease",
    estimation_method: Optional[str] = None,
    estimate_type: str = "adjusted",
    rate_int_pct: Optional[float] = None,
    rate_cmp_pct: Optional[float] = None,
    ratio: Optional[tuple[str, float, float, float]] = None,
    p_value: Optional[float] = None,
    native_unit: str = "events",
    annual_volume: Optional[int] = None,
    k_outcomes: Optional[int] = None,
    q_value: Optional[float] = None,
    spec_stable: Optional[tuple[int, int]] = None,
    negative_control: Optional[tuple[str, float, float, float]] = None,
    replication: Optional[str] = None,
    decimals: int = 1,
    design: str = "observational",
    mcid_status: str = "prespecified",
    harm_pp: Optional[float] = None,
    harm_weight: float = 1.0,
    harm_label: str = "",
    mcid_nnt: Optional[float] = None,
) -> Report:
    """Statement from an externally estimated absolute risk difference and 95% CI,
    in percentage points (intervention minus comparator). Classification uses
    the values exactly as supplied. Statistical significance is read from the CI;
    no P value is reconstructed from it (supply the model's P value if needed,
    e.g. for multiplicity adjustment). An E-value is computed only when `ratio`
    is a risk ratio ('RR'); other ratios (HR, OR) are displayed only."""
    mcid_pp = _resolve_mcid(mcid_pp, mcid_nnt)
    be = _breakeven(harm_pp, harm_weight)
    _check_common(mcid_pp, benefit, decimals, mcid_status, design)
    vals = (ard_pp, ci_lower_pp, ci_upper_pp)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
        raise ValueError("ard_pp and its CI limits must be finite numbers")
    if not (-100 <= ci_lower_pp <= ard_pp <= ci_upper_pp <= 100):
        raise ValueError("need -100 <= ci_lower_pp <= ard_pp <= ci_upper_pp <= 100")
    for r in (rate_int_pct, rate_cmp_pct):
        if r is not None and not (0 <= r <= 100):
            raise ValueError("event rates must lie between 0 and 100 percent")
    if p_value is not None and not (math.isfinite(p_value) and 0 <= p_value <= 1):
        raise ValueError("p_value must lie between 0 and 1")
    rr_ci, ratio_txt = None, None
    if ratio:
        name, est, rlo, rhi = ratio
        if not (0 < rlo <= est <= rhi):
            raise ValueError("ratio CI must satisfy 0 < lower <= estimate <= upper")
        ratio_txt = f"adjusted {name} {est:.2f} (95% CI {rlo:.2f} to {rhi:.2f})"
        if name.upper() == "RR":
            rr_ci = (rlo, rhi)
    return _compose(outcome=outcome, intervention=intervention, comparator=comparator,
                    p_i=None if rate_int_pct is None else rate_int_pct / 100,
                    p_c=None if rate_cmp_pct is None else rate_cmp_pct / 100,
                    d_pp=ard_pp, lo_pp=ci_lower_pp, hi_pp=ci_upper_pp, adjusted=True,
                    estimation_method=estimation_method, estimate_type=estimate_type,
                    ratio_txt=ratio_txt, rr_ci=rr_ci,
                    pv=p_value, mcid_pp=mcid_pp, mcid_source=mcid_source, mcid_status=mcid_status,
                    benefit=benefit, design=design, native_unit=native_unit,
                    annual_volume=annual_volume, k_outcomes=k_outcomes, q_value=q_value,
                    spec_stable=spec_stable, negative_control=negative_control,
                    replication=replication, decimals=decimals,
                    breakeven=be, harm_pp=harm_pp, harm_weight=harm_weight, harm_label=harm_label,
                    mcid_nnt=mcid_nnt)
