"""
Z3 proof that the clinical-significance classification rule in clinsig.py
is exhaustive and mutually exclusive: for every real CI [L, U] with L <= U
and every MCID M > 0, exactly one category applies.

It also proves the tipping points (the MCIDs at which the label changes)
are exact: meaningful benefit iff 0 < M <= L; meaningful harm iff
0 < M <= -U; trivial iff M > max(-L, U).

It also proves the rule agrees with the plain-language intent:
  * "trivial" implies the whole CI lies strictly inside (-M, M)
  * a CI that excludes zero yet is "trivial" is possible (statistically
    significant but clinically trivial — the case the standard exists for)
  * no CI can be labelled benefit while containing a meaningful harm, etc.

The proof imports `_rule` from clinsig.py, so it checks the code that
generates the sentences, not a separate re-typing of it.
Run:  python verify_rule.py
"""
import itertools

from z3 import And, Implies, Not, Or, Real, Solver, sat, unsat

from clinsig import CATEGORIES, _rule, _tipping_rule

L, U, M = Real("L"), Real("U"), Real("M")
domain = And(L <= U, M > 0)
cats = _rule(L, U, M, And, Or, Not)
assert set(cats) == set(CATEGORIES)


def prove(claim, name):
    s = Solver()
    s.add(domain, Not(claim))
    r = s.check()
    if r == unsat:
        print(f"PROVED   {name}")
        return True
    print(f"FAILED   {name}  counterexample: {s.model()}")
    return False


def possible(claim, name):
    s = Solver()
    s.add(domain, claim)
    r = s.check()
    print(f"{'WITNESS ' if r == sat else 'NO CASE '} {name}" + (f"  e.g. {s.model()}" if r == sat else ""))
    return r == sat


ok = True
ok &= prove(Or(*cats.values()), "exhaustive: every CI gets a category")
tips = _tipping_rule(L, U, M, And, Or, Not)
for c, cond in tips.items():
    ok &= prove(cats[c] == cond, f"tipping point: {c} exactly when its MCID condition holds")
for a, b in itertools.combinations(CATEGORIES, 2):
    ok &= prove(Not(And(cats[a], cats[b])), f"exclusive: {a} / {b}")

ok &= prove(Implies(cats["trivial"], And(L > -M, U < M)), "trivial => CI inside (-M, M)")
ok &= prove(Implies(cats["meaningful_benefit"], L > 0), "meaningful benefit => statistically significant benefit")
ok &= prove(Implies(cats["meaningful_harm"], U < 0), "meaningful harm => statistically significant harm")
ok &= prove(Implies(cats["meaningful_benefit"], Not(L <= -M)), "benefit label never hides a meaningful harm")
ok &= prove(Implies(cats["meaningful_harm"], Not(U >= M)), "harm label never hides a meaningful benefit")
ok &= prove(
    Implies(Or(cats["inconclusive_benefit_possible"], cats["inconclusive_both_possible"]), U >= M),
    "'benefit possible' => CI reaches benefit MCID",
)
ok &= prove(
    Implies(Or(cats["inconclusive_harm_possible"], cats["inconclusive_both_possible"]), L <= -M),
    "'harm possible' => CI reaches harm MCID",
)

# every category is actually reachable (no dead labels)
for c in CATEGORIES:
    ok &= possible(cats[c], f"reachable: {c}")
ok &= possible(And(cats["trivial"], Or(L > 0, U < 0)), "statistically significant yet clinically trivial")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
