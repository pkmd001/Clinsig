"""
clinsig_batch — run the clinical-significance standard over a whole table
of outcomes, with Benjamini–Hochberg adjustment across each outcome family.

Input: a CSV (or DataFrame), one row per outcome.

Required columns
  outcome, intervention, comparator, mcid_pp (or mcid_nnt), mcid_source, benefit
  (benefit = "decrease" | "increase"), and for each row EITHER
    x_int, n_int, x_cmp, n_cmp                 unadjusted 2 x 2 counts, OR
    adj_ard_pp, adj_ci_lower_pp, adj_ci_upper_pp
                                               an externally estimated (adjusted)
                                               risk difference and 95% CI, in
                                               percentage points

Optional columns (blank = omitted from the sentence)
  family            outcomes sharing a family are BH-adjusted together
                    (default: every row in the file is one family)
  p_value           supply your own p (e.g., from an adjusted model);
                    otherwise a two-proportion z-test p is used
  ratio             "RR" (default) or "OR"
  hr, hr_lo, hr_hi  hazard ratio to display instead of RR/OR
  native_unit, annual_volume
  spec_stable, spec_total
  nc_name, nc_ard, nc_lo, nc_hi             negative-control outcome (pp)
  replication
  design            "observational" (default) or "trial"
  mcid_status       "prespecified" (default), "illustrative" or "post hoc"
  mcid_nnt          optional threshold NNT; MCID = 100 / mcid_nnt (leave mcid_pp blank)
  harm_pp           optional incremental absolute risk of harm vs the comparator (pp);
                    reports the supplementary weighted break-even benefit threshold
                    (harm_weight x harm_pp). It never replaces mcid_pp.
  harm_weight, harm_label   optional (weight default 1 = 1:1; must be > 0)
  estimation_method, rate_int_pct, rate_cmp_pct   for adjusted rows
                    (adjusted rows in a family of >1 outcomes must supply p_value)

Output: the input table plus p_value_used, q_value, k_in_family, category,
statistically_significant, ard_pp, ard_lo_pp, ard_hi_pp, core_sentence,
sentence (extended).

CLI:
  python clinsig_batch.py outcomes.csv results.csv [--markdown results.md]
"""
from __future__ import annotations

import argparse
import math
from typing import Optional

import pandas as pd

from clinsig import LABELS, Z95, _ci_decimals, _fmt, _fmt_limit, bh_adjust, fmt_q, report, report_adjusted, two_prop_p
from scipy.stats import norm

REQUIRED = ["outcome", "intervention", "comparator", "mcid_source", "benefit"]   # plus mcid_pp or mcid_nnt
COUNTS = ["x_int", "n_int", "x_cmp", "n_cmp"]
ADJ = ["adj_ard_pp", "adj_ci_lower_pp", "adj_ci_upper_pp"]


def _get(row, col, cast=None):
    """Return row[col] or None if missing/blank."""
    if col not in row.index:
        return None
    v = row[col]
    if v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip()):
        return None
    return cast(v) if cast else v


def _is_adjusted(r) -> bool:
    got = [_get(r, c) is not None for c in ADJ]
    if any(got) and not all(got):
        raise ValueError(f"row {r.name}: give all of {ADJ} or none")
    return all(got)


def _common(r):
    ss, st = _get(r, "spec_stable", int), _get(r, "spec_total", int)
    nc = None
    if _get(r, "nc_name") is not None:
        nc = (str(r["nc_name"]), float(r["nc_ard"]), float(r["nc_lo"]), float(r["nc_hi"]))
    return dict(
        outcome=str(r["outcome"]), intervention=str(r["intervention"]), comparator=str(r["comparator"]),
        mcid_pp=_get(r, "mcid_pp", float), mcid_nnt=_get(r, "mcid_nnt", float), mcid_source=_get(r, "mcid_source", str) or "",
        benefit=str(r["benefit"]).strip().lower(),
        native_unit=_get(r, "native_unit", str) or "events",
        annual_volume=_get(r, "annual_volume", int),
        k_outcomes=int(r["k_in_family"]) if r["k_in_family"] > 1 else None,
        q_value=float(r["q_value"]) if r["k_in_family"] > 1 else None,
        mcid_status=(_get(r, "mcid_status", str) or "prespecified").strip().lower(),
        harm_pp=_get(r, "harm_pp", float),
        harm_weight=1.0 if _get(r, "harm_weight", float) is None else _get(r, "harm_weight", float),
        harm_label=_get(r, "harm_label", str) or "",
        spec_stable=(ss, st) if ss is not None and st is not None else None,
        negative_control=nc, replication=_get(r, "replication", str),
        design=(_get(r, "design", str) or "observational").strip().lower(),
    )


def run_batch(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if not ({"mcid_pp", "mcid_nnt"} & set(df.columns)):
        missing.append("mcid_pp (or mcid_nnt)")
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    df = df.copy().reset_index(drop=True)
    adjusted = [_is_adjusted(r) for _, r in df.iterrows()]
    df["_adjusted"] = adjusted
    for i, r in df.iterrows():
        if not r["_adjusted"]:
            if any(c not in df.columns or _get(r, c) is None for c in COUNTS):
                raise ValueError(f"row {i}: needs either counts {COUNTS} or adjusted columns {ADJ}")
            x1, n1, x2, n2 = (float(r[c]) for c in COUNTS)
            if not all(v.is_integer() for v in (x1, n1, x2, n2)) or n1 <= 0 or n2 <= 0 \
                    or not (0 <= x1 <= n1 and 0 <= x2 <= n2):
                raise ValueError(f"impossible counts in row {i}")

    # 1. p-values. Counts: two-proportion z-test unless supplied. Adjusted rows:
    #    no P value is reconstructed from the CI; the model's P value must be
    #    supplied when the row is one of several outcomes in a family.
    fam = df["family"].fillna("(all)") if "family" in df.columns else pd.Series(["(all)"] * len(df))
    df["_family"] = fam.astype(str)
    sizes = df["_family"].map(df["_family"].value_counts())
    p_used = []
    for i, r in df.iterrows():
        p = _get(r, "p_value", float)
        if p is not None and not (math.isfinite(p) and 0 <= p <= 1):
            raise ValueError(f"row {i}: p_value must lie between 0 and 1, got {p}")
        if p is None and r["_adjusted"]:
            if sizes[i] > 1:
                raise ValueError(f"row {i}: adjusted outcome in a family of {sizes[i]} needs its model-derived "
                                 "p_value for multiplicity adjustment")
        elif p is None:
            p = two_prop_p(int(r.x_int), int(r.n_int), int(r.x_cmp), int(r.n_cmp))
        p_used.append(p)
    df["p_value_used"] = p_used

    # 2. BH within each family
    df["q_value"] = float("nan")
    df["k_in_family"] = 0
    for f, idx in df.groupby("_family").groups.items():
        idx = list(idx)
        df.loc[idx, "k_in_family"] = len(idx)
        if len(idx) > 1:
            df.loc[idx, "q_value"] = bh_adjust([float(v) for v in df.loc[idx, "p_value_used"]])

    # 3. sentences
    out = {k: [] for k in ("category", "statistically_significant", "ard_pp", "ard_lo_pp",
                           "ard_hi_pp", "mcid_used_pp", "tip_meaningful_max_mcid_pp", "tip_trivial_above_mcid_pp",
                           "breakeven_pp", "breakeven_status", "mcid_below_breakeven",
                           "core_sentence", "sentence")}
    for _, r in df.iterrows():
        hr = _get(r, "hr", float)
        hr_t = ("HR", hr, float(r["hr_lo"]), float(r["hr_hi"])) if hr is not None else None
        if r["_adjusted"]:
            rep = report_adjusted(
                ard_pp=float(r["adj_ard_pp"]), ci_lower_pp=float(r["adj_ci_lower_pp"]),
                ci_upper_pp=float(r["adj_ci_upper_pp"]),
                estimation_method=_get(r, "estimation_method", str),
                rate_int_pct=_get(r, "rate_int_pct", float), rate_cmp_pct=_get(r, "rate_cmp_pct", float),
                ratio=hr_t, p_value=None if pd.isna(r["p_value_used"]) else float(r["p_value_used"]), **_common(r))
        else:
            rep = report(
                x_int=int(r.x_int), n_int=int(r.n_int), x_cmp=int(r.x_cmp), n_cmp=int(r.n_cmp),
                ratio=(_get(r, "ratio", str) or "RR").upper(), ratio_override=hr_t, **_common(r))
        out["category"].append(rep.category)
        out["statistically_significant"].append(rep.statistically_significant)
        out["ard_pp"].append(rep.ard_pp[0]); out["ard_lo_pp"].append(rep.ard_pp[1]); out["ard_hi_pp"].append(rep.ard_pp[2])
        out["mcid_used_pp"].append(rep.mcid_pp)
        tp = rep.tipping
        out["tip_meaningful_max_mcid_pp"].append(tp["meaningful_benefit_max_mcid"] or tp["meaningful_harm_max_mcid"])
        out["tip_trivial_above_mcid_pp"].append(tp["trivial_above_mcid"])
        out["breakeven_pp"].append(rep.breakeven_pp)
        out["breakeven_status"].append(rep.breakeven_status)
        out["mcid_below_breakeven"].append(rep.mcid_below_breakeven)
        out["core_sentence"].append(rep.core_sentence)
        out["sentence"].append(rep.sentence)
    for k, v in out.items():
        df[k] = v
    return df.drop(columns=["_family", "_adjusted"])


def _md_ci(r) -> str:
    k = _ci_decimals(r.ard_lo_pp, r.ard_hi_pp, float(r.mcid_used_pp), 1)
    return (f"{_fmt(r.ard_pp, k)} ({_fmt_limit(r.ard_lo_pp, float(r.mcid_used_pp), k)} to "
            f"{_fmt_limit(r.ard_hi_pp, float(r.mcid_used_pp), k)})")


def to_markdown(res: pd.DataFrame) -> str:
    """Summary table + full sentences, grouped by family."""
    out = ["# Results — clinical vs statistical significance\n"]
    fam = res["family"].fillna("(all)") if "family" in res.columns else pd.Series(["(all)"] * len(res))
    for f in dict.fromkeys(fam):
        sub = res[fam == f]
        if f != "(all)":
            out.append(f"## {f}\n")
        out.append("| Outcome | ARD, pp (95% CI) | q | Stat. sig. | Clinical classification |")
        out.append("|---|---|---|---|---|")
        for _, r in sub.iterrows():
            out.append(
                f"| {r.outcome} | {_md_ci(r)} "
                f"| {'–' if pd.isna(r.q_value) else fmt_q(r.q_value).lstrip('= ')} | {'Yes' if r.statistically_significant else 'No'} "
                f"| {LABELS[r.category]} |"
            )
        out.append("")
        for _, r in sub.iterrows():
            out.append(f"- {r.sentence}")
        out.append("")
    # the cross-tab the standard exists to expose
    ct = pd.crosstab(res["statistically_significant"].map({True: "Stat. significant", False: "Not stat. significant"}),
                     res["category"].map(LABELS))
    ct.index.name, ct.columns.name = None, None
    out.append("## Statistical vs clinical significance\n")
    out.append(ct.to_markdown() if _has_tabulate() else ct.to_string())
    return "\n".join(out) + "\n"


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main(argv: Optional[list[str]] = None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_csv")
    ap.add_argument("output_csv")
    ap.add_argument("--markdown", help="also write a readable summary (.md)")
    a = ap.parse_args(argv)
    res = run_batch(pd.read_csv(a.input_csv))
    res.to_csv(a.output_csv, index=False)
    if a.markdown:
        with open(a.markdown, "w", encoding="utf-8") as fh:
            fh.write(to_markdown(res))
    n_triv = ((res.category == "trivial") & res.statistically_significant).sum()
    print(f"{len(res)} outcomes written to {a.output_csv}; "
          f"{n_triv} statistically significant but clinically trivial.")


if __name__ == "__main__":
    main()
