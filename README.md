# ClinSig v1.6.0 — reporting clinical and statistical significance

ClinSig writes a standardized results statement for binary outcomes, so no number or classification is transcribed by hand. It classifies each result as clinically meaningful (benefit or harm), clinically trivial, or inconclusive by comparing the 95% CI of the absolute risk difference with a prespecified minimal clinically important difference (MCID). Statistical significance is reported separately.

ClinSig operationalizes established principles (equivalence testing, GRADE imprecision thresholds, Man-Son-Hing et al. 2002); it is not a new statistical test. Every classification is conditional on the MCID the investigator specifies.

## Web calculator

For single comparisons without programming: **https://pkmd001.github.io/Clinsig/** (source in `docs/index.html`). It runs the same rule and produces the same statements as `clinsig.py`, entirely in the browser. Batch processing, multiplicity adjustment and the Z3 proof remain in the Python package.

## Files
- `clinsig.py`: `report(...)` for unadjusted 2×2 counts and `report_adjusted(...)` for externally estimated (adjusted) risk differences, plus helpers: Newcombe CI, RR/OR, NNT, Benjamini-Hochberg q values and E-values.
- `clinsig_batch.py`: runs a whole outcome table (counts or adjusted rows), with Benjamini-Hochberg adjustment within each outcome family.
- `verify_rule.py`: a Z3 proof that the six categories are mutually exclusive and collectively exhaustive for all real L ≤ U and M > 0. It imports the same `_rule` function the generator uses.
- `test_clinsig.py`, `test_clinsig_batch.py`, `test_review_fixes.py`: literature reference values (Newcombe 1998, Benjamini-Hochberg, VanderWeele & Ding) and Hypothesis property-based tests.
- `outcomes_template.csv`, `example_results.md`: batch template and worked output.

## Setup
```
pip install scipy pandas z3-solver hypothesis pytest
python verify_rule.py      # proof — should end "ALL CHECKS PASSED"
pytest -q                  # tests
```

## Two statements per outcome
- **Core** (`r.core_sentence`, about 50 words): event rates, risk difference with CI, relative effect, MCID, classification, statistical significance, and the threshold NNT at which the result would be clinically meaningful. Suited to abstracts, tables and Results text.
- **Extended** (`r.sentence`): adds the number of patients per additional or avoided event, multiplicity, specification robustness, the E-value, a negative control, effects per 1,000 patients and per year, and a statement that observational associations are not necessarily causal.

## Usage
```python
from clinsig import report, report_adjusted

# Unadjusted counts (independent groups)
r = report("30-day mortality", "Friday surgery", "Monday surgery",
           5455, 669184, 4152, 759969,
           mcid_pp=0.5, mcid_source="", mcid_status="illustrative",  # or "prespecified" (default) / "post hoc"
           benefit="decrease",            # or "increase" (e.g., textbook outcome)
           native_unit="deaths", decimals=2)
print(r.core_sentence)
print(r.sentence)

# Adjusted estimate from regression standardization, matching, IPW, clustered data...
a = report_adjusted("30-day mortality", "Robotic", "Laparoscopic",
                    ard_pp=-0.27, ci_lower_pp=-0.30, ci_upper_pp=-0.24,
                    mcid_pp=0.5, mcid_source="Delphi panel, ref",
                    estimation_method="regression standardization",
                    ratio=("RR", 0.80, 0.70, 0.92),   # optional; an E-value is computed only for RR
                    p_value=0.001)                    # optional; never reconstructed from the CI
```
`design="observational"` (default) words effects as associations ("1 additional death per 372 patients"); `design="trial"` uses number needed to treat or harm.

## Tipping points: the MCID (or NNT) at which a result becomes clinically significant
For a benefit-oriented 95% CI [L, U], the classification changes at only two MCIDs:
- **meaningful benefit** for any MCID ≤ L (threshold NNT ≥ 100/L), if L > 0; **meaningful harm** for any MCID ≤ −U (threshold NNT ≥ 100/−U), if U < 0. The threshold NNT (100/MCID) applies in either direction, because the MCID is symmetric
- **clinically trivial** for any MCID > max(−L, U)
- **inconclusive** in between

ClinSig reports these in every extended statement and in `report.tipping`, so readers can apply their own threshold. Z3 proves the tipping points are exact for every CI and MCID. Displayed values are rounded conservatively, so a displayed threshold always gives the stated category.
```python
from clinsig import tipping_points
tipping_points(0.40, 2.61)   # benefit-oriented CI in percentage points
```
Example (surgeon's-birthday study): "clinically meaningful harm for any MCID up to 0.39 percentage points (threshold NNT 251 or more), clinically trivial for any MCID above 2.61 percentage points (threshold NNT below 39), and inconclusive in between."

## MCID from a threshold NNT
Clinicians often think in numbers needed to treat. A threshold NNT judged worthwhile converts directly: **MCID (percentage points) = 100 / NNT**.

| Threshold NNT | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|
| MCID (points) | 10 | 5 | 2 | 1 | 0.5 |

```python
from clinsig import mcid_from_nnt
mcid_from_nnt(50)   # 2.0
report_adjusted("30-day mortality", "A", "B", -3.0, -4.5, -2.2, None, "surgeon survey", mcid_nnt=50)
# "... With a prespecified MCID of ±2 percentage points (threshold NNT 50; surgeon survey) ..."
```
Use the NNT judged clinically worthwhile for the outcome's time horizon, not the study's observed NNT. Supplying both `mcid_pp` and a conflicting `mcid_nnt` is an error. At 1:1 weighting, the break-even threshold below is the point where the number of patients treated per event prevented equals the number treated per added harm.

## Weighted break-even benefit threshold (optional, supplementary)
For an intervention with a quantifiable added risk of harm, ClinSig can report a weighted break-even benefit threshold, `harm_weight × harm_pp`: the minimum benefit needed to offset the specified harm under an assumed weighting (default 1:1). It is a **reference for choosing an MCID**, not a validated MCID and not a determination of net clinical benefit, and it **never replaces the ±MCID** used for classification: it says how much benefit offsets the harm, not how much worsening of the primary outcome is acceptable.
```python
from clinsig import breakeven_threshold
breakeven_threshold(3.0)        # 3.0 pp (3% incremental perioperative stroke or death)
breakeven_threshold(3.0, 2.0)   # 6.0 pp if one harm is weighted as 2 avoided events

report_adjusted("Stroke at 5 years", "Endarterectomy", "Medical therapy", -4.0, -6.5, -1.5,
                mcid_pp=2.0, harm_pp=3.0, harm_label="perioperative stroke or death")
```
The extended statement reports whether the benefit CI lies at or above the threshold (`exceeds`), includes it (`includes`), lies below it (`below`), or whether the threshold exceeds the largest possible risk reduction of 100 points (`infeasible`). A supplied MCID below the threshold is flagged in the core statement.

Use it with care:
- `harm_pp` is the **incremental** risk vs the comparator, not the intervention's complication rate.
- Benefit and harm should refer to the same, explicitly stated time horizon.
- Do not count a harm that is already part of the primary outcome.
- Both benefit and harm are uncertain; consider the harm's upper confidence limit.
- Reaching the threshold does not establish positive net benefit.

### Other ways to set an MCID for binary outcomes
- Expert consensus (Delphi or RAND/UCLA panels)
- Patient preference (discrete-choice experiments, threshold technique)
- Benefit–harm trade-off / smallest worthwhile effect (patients elicited directly)
- Decision-analytic or cost-effectiveness thresholds
- Published trial target differences and noninferiority margins (DELTA2 guidance)
- GRADE minimally contextualized thresholds (per 1,000 patients)
Anchor- and distribution-based methods are designed for patient-reported scores, not binary outcomes.

## Batch mode
```
python clinsig_batch.py outcomes.csv results.csv --markdown results.md
```
- Required for every row: `outcome, intervention, comparator, mcid_pp, mcid_source, benefit`, plus EITHER `x_int, n_int, x_cmp, n_cmp` (counts) OR `adj_ard_pp, adj_ci_lower_pp, adj_ci_upper_pp` (adjusted estimate, percentage points). Optional for adjusted rows: `estimation_method, rate_int_pct, rate_cmp_pct, p_value`. An adjusted row in a family of more than 1 outcome must supply its model-derived `p_value` for multiplicity adjustment.
- `mcid_nnt` (optional): threshold NNT; leave `mcid_pp` blank and the MCID is 100 / `mcid_nnt`. Output adds `mcid_used_pp`, plus `tip_meaningful_max_mcid_pp` and `tip_trivial_above_mcid_pp` for every row.
- `mcid_status`: `prespecified` (default), `illustrative` or `post hoc`; it is printed in both statements.
- `harm_pp, harm_weight, harm_label` (optional): report the supplementary break-even threshold. `harm_weight` must be > 0. Output adds `breakeven_pp`, `breakeven_status`, `mcid_below_breakeven`.
- Every supplied `p_value` must lie between 0 and 1.
- `family`: outcomes in the same family are Benjamini-Hochberg-adjusted together. Significance before adjustment is labelled as such.
- `spec_stable, spec_total`: specification-robustness counts are supplied by the investigator from their own analyses; ClinSig does not compute them.
- Output columns include `q_value`, `category`, `statistically_significant`, the risk difference with its CI, `core_sentence` and `sentence`.

## Decision rule (benefit-oriented CI [L, U], MCID M)
| Category | Condition |
|---|---|
| Meaningful benefit | L ≥ M |
| Meaningful harm | U ≤ −M |
| Clinically trivial | −M < L and U < M |
| Inconclusive (benefit / harm / both possible) | otherwise, by which of U ≥ M, L ≤ −M holds |

## Methods notes
- Risk-difference CI from counts: Newcombe hybrid score (method 10); reliable with rare events and zero cells. Assumes independent groups; for matched, weighted or clustered data use `report_adjusted`.
- Displayed CI limits use at least as many decimals as the MCID (an MCID of 0.23 shows the CI to 2 decimals) and never appear on the wrong side of ±MCID.
- Classification uses the unrounded values in percentage points, so a CI limit exactly equal to ±MCID is classified correctly (no unit round trip).
- Displayed CI limits gain decimals (up to 6) if rounding would place them on ±MCID, and are labelled "just below/above" the MCID if still needed, so the printed CI never contradicts the classification.
- Effect wording ("additional"/"fewer") follows the direction of the raw difference, for harmful and favorable outcomes alike.
- Adjusted inputs: no P value is reconstructed from the CI (adjusted CIs are often asymmetric); significance is reported as "95% CI excludes 0". Supplied P values must lie in [0, 1].
- Differences are labelled "unadjusted" (counts) or "adjusted (method)". The classification is a descriptive comparison of the CI with ±MCID, not a formal equivalence or noninferiority test.
- Ratio CIs: Katz (RR) and Woolf (OR), with a 0.5 Haldane correction for zero cells.
- E-value: the CI E-value to the null (VanderWeele & Ding 2017), computed only from a risk ratio; equals 1 whenever the CI includes 1. From counts it reflects the unadjusted association. Supplied HRs and ORs are displayed ("as supplied") but not converted. With zero events in both groups the relative effect and E-value are reported as not estimable.
- The MCID is symmetric (±M). Separate benefit and harm thresholds are a planned extension.

## Testing and verification
```
python verify_rule.py        # Z3 proof of the decision rule (33 checks)
python -m pytest -q          # 77 tests, including Hypothesis property-based tests
```

## Changelog
- **1.6.0**: the core statement now ends with the threshold NNT at which the result would be clinically meaningful (or states that no threshold can make it so when the CI includes 0), replacing the half/double-MCID sentence, which remains in the extended statement.
- **1.5.0**: one term for thresholds: "threshold NNT" (100/MCID) in both directions; observed effects worded as patients per additional or fewer event for trials as well as observational data (Altman NNT notation kept when the CI includes 0).
- **1.4.1**: `estimate_type` argument for supplied estimates (e.g., `estimate_type=""` for a trial's Kaplan-Meier risk difference, which is not adjusted).
- **1.4.0**: tipping points: the MCIDs and threshold NNTs/NNHs at which the classification changes (`tipping_points`, extended statement, `report.tipping`, batch columns), proved exact with Z3 and rounded conservatively for display.
- **1.3.0**: MCID from a threshold NNT (`mcid_from_nnt`, `mcid_nnt` argument and batch column), stated in both statements.
- **1.2.0**: break-even threshold made supplementary (`breakeven_threshold`; never substituted for the ±MCID), status vs the benefit CI, infeasible thresholds (>100 points) reported; displayed CI limits keep the MCID's precision and stay on the correct side of ±MCID; scientific notation for tiny values; `harm_weight` and every `p_value` validated in batch mode; minimum dependency versions tested.
- **1.1.0**: break-even MCID (`breakeven_mcid`, `harm_pp`/`harm_weight`/`harm_label`), flag when a supplied MCID is below break-even, `break-even` MCID status, batch columns.
- **1.0.0**: corrected favorable-outcome wording; exact classification at MCID boundaries for adjusted inputs; no P-value reconstruction for adjusted inputs; MCID status (prespecified/illustrative/post hoc); unadjusted/adjusted labels; E-value restricted to RR; zero-event handling; input validation for P values; robust formatting of very small CIs.

## License and citation
MIT License (see `LICENSE`). Please cite the accompanying research letter and the archived release (`CITATION.cff`).

## Tested environment
Python 3.13 with the minimum versions in `requirements.txt` (numpy 2.1, scipy 1.14.1, pandas 2.2.3, z3-solver 4.13, hypothesis 6.100, pytest 8.0, matplotlib 3.9.2): all tests and the Z3 proof pass.
