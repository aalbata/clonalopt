# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Tests of the study with other rules, to see whether the conclusions depend on the rules.

``evaluation.summarize`` counts objectives within a small margin (TIE) as equal. Its signed-rank tests
over all problems count the problems with a shared model as one unit and use the exact distribution,
and they are corrected together for all budgets of an experiment. This script computes the tests of
comparison.csv, control.csv and overall.csv once more without the margin, with the normal approximation
of the signed-rank test, with every problem as its own unit and with a separate correction for each
budget. The tests of the step-size control over all problems are corrected over the three budgets with
both sets of rules.

Writes results/robustness.csv, one row per test, with the columns
    table                    comparison, control or overall, the file with the test
    test                     method or variant that is compared with the default settings
    budget, problem          budget and problem; "all" for the tests over all problems
    p_holm, result           corrected p-value and result with the rules of the study
    p_holm_other, result_other
                             the same with the other rules
The results of the tests over all problems are "significant" and "not significant" at the level 0.05.

Usage, from the clonalopt folder, after all experiments that ``evaluation.summarize`` needs:
    python -m evaluation.robustness
"""

import argparse
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

from . import summarize as S


def normal_signed_rank(differences, units=None):
    """Two-sided signed-rank test with the normal approximation; half of the zeros count as positive.
    Every difference is its own unit, whatever ``units`` says."""
    d = np.asarray(differences, dtype=float)
    return 1.0 if np.all(d == 0.0) else float(stats.wilcoxon(d, zero_method="zsplit", method="asymptotic").pvalue)


def tests(released, without, variants, others, by_budget=False):
    """{(table, test, budget, problem): (corrected p-value, result)}."""
    out = {}
    for r in S.comparison_rows(released, others):
        out["comparison", r["method"], r["budget"], r["problem"]] = r["p_holm"], r["result"]
    for r in S.control_rows(released, without):
        out["control", "step-size control", r["budget"], r["problem"]] = r["p_holm"], r["result"]
    families = defaultdict(list)
    for r in S.overall_rows(released, without, variants, others):
        split = by_budget and not r["family"].startswith("step-size control")
        families[r["family"], r["budget"] if split else None].append(r)
    for (family, _), rows in families.items():
        for r, p in zip(rows, S.holm([r["p"] for r in rows])):
            out["overall", f"{family}: {r['comparison']}", r["budget"], "all"] = p, "significant" if p <= 0.05 else "not significant"
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    released, without = S.outcomes("released")["released"], S.outcomes("control")["adaptive-off"]
    others = {label: {x: runs for x, runs in by.items() if x != "end"} for label, by in S.outcomes("comparison").items()}
    variants = {name: S.outcomes(name) for name in ("settings", "populations", "elements")}
    here = tests(released, without, variants, others)
    kept = S.TIE, S.signed_rank
    S.TIE, S.signed_rank = 0.0, normal_signed_rank
    try:
        other = tests(released, without, variants, others, by_budget=True)
    finally:
        S.TIE, S.signed_rank = kept
    S.write("robustness.csv", [
        {"table": table, "test": test, "budget": budget, "problem": problem, "p_holm": float(p), "result": result,
         "p_holm_other": float(other[table, test, budget, problem][0]), "result_other": other[table, test, budget, problem][1]}
        for (table, test, budget, problem), (p, result) in here.items()])


if __name__ == "__main__":
    sys.exit(main())
