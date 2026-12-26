# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Tables of the study, computed from the runs in results/runs_*.csv.

Runs are ordered by the feasibility rules throughout: a feasible run is better than an infeasible
one, feasible runs are compared by the objective and infeasible runs by the mean constraint
violation. f* is the best known value of ``clonalopt.references`` and the relative gap is
(f - f*) / max(1, |f*|).

Runs are equally good in all comparisons of methods and settings when they are feasible and their
objectives lie within TIE max(1, |f|) of the lowest objective f of the compared runs. For paired runs,
f is the lower objective of the two runs of a pair. Most of the published runs of the 2020 competition
are given with seven or eight digits, so smaller differences cannot be judged. The scores that choose
the settings (selection.csv, draws.csv) and the performance measure of the suite compare the
objectives without this margin.

In all files, ``equality`` is the number of equality constraints that the official code returns.
Values that do not exist are left empty, for example the mean objective without a feasible run.

problems.csv, one row per problem and budget for the released settings
    feasible_runs, feasible_rate   runs with a feasible design, and their share of all runs
    near_runs                      feasible runs with a relative gap of at most 0.01
    success_runs                   feasible runs with f - f* <= 1e-8, the success rule of the suite
    feasible_in_most_runs          more than half of the runs are feasible
    near_best_known                the median run is feasible with a relative gap of at most 0.01
    best_f, median_f, worst_f and best_v, median_v, worst_v
                                   objective and violation of the best, median and worst run
    mean_f, std_f                  mean and sample standard deviation over the feasible runs
    mean_v                         mean violation over all runs
    best_gap, median_gap           relative gap of the best run and the median run when feasible
    violated_over_1, violated_0.01_to_1, violated_below_0.01
                                   number of constraints that the median run violates by these
                                   amounts, the vector c of the rules of the suite (100,000
                                                                  evaluations and the budget of the suite)
totals.csv, counts by group of problems (all, not used for the choice, category, number of
    variables, equality constraints) for every method and budget, with 95 percent bootstrap
    intervals over the runs for the two counts. The official code returns one inequality and one
    equality constraint for RC31 that are always zero, so RC31 belongs to the problems without
    equality constraints
repeated_runs.csv, one row per problem: the best of REPEATED runs of 10,000 evaluations against one
    run of 100,000 evaluations of the released settings. For every long run, the short runs are drawn
    without replacement from the stored runs with other indices. The columns give the exact
    probabilities, averaged over the long runs, that the short runs or the long run end better, and
    the probabilities of a feasible result and of one near the best known value
repeated_populations.csv, one row per number of antibodies and problem: the same short runs of the
    released settings against one run of 100,000 evaluations with this number of antibodies
comparison.csv, one row per problem, budget and other optimizer: feasible runs, runs near the best
    known value and the median run of both methods, and a two-sided Wilcoxon rank-sum test of the
    25 + 25 runs (normal approximation with corrections for ties and continuity) with Holm's
    correction over the problems. ``result`` is "clonalopt better" or "method better" when the
    corrected p is at most 0.05, and "no significant difference" otherwise
ranks.csv, mean rank of every optimizer at each budget: the runs of all optimizers on a problem are
    pooled and ranked, and the mean rank of the runs of an optimizer is averaged over the problems;
    competition_measure is the performance measure of the rules of the suite, 0 for a method with
    the best results on every problem and 1 for one with the worst
control.csv, one row per problem and budget: pairs of runs with and without the step-size control,
    counted as wins, ties and losses of the control, with a two-sided exact sign test, which leaves
    out the ties, and Holm's correction over the problems. ``result`` is "control better", "control
    worse" or "no significant difference"
variants.csv, one row per changed setting and budget: problems feasible in most runs and near the
    best known value, and the paired score against the released settings (share of pairs won by the
    variant plus half of the ties), averaged over the problems, by number of variables and for the
    power system problems
overall.csv, tests over problems: two-sided Wilcoxon signed-rank tests over the problems, in which the
    problems of one entry of SHARED_MODELS count as one unit (``units`` is the number of units).
    Differences of equal size receive the mean of their ranks, and the distribution of the rank sum
    is computed exactly for the ranks obtained. The value of a problem is the number of pairs won
    minus the number lost for changed settings and the step-size control, and the difference of the
    sums of pooled ranks for the other optimizers. effect is the mean share of pairs won, a tie
    counting one half (0.5 means no difference), or the mean rank of the other optimizer minus that
    of clonalopt (0 means no difference, positive values favor clonalopt). Holm's correction covers
    all tests of an experiment (family), over its settings or optimizers and its budgets.
    p_separate and p_holm_separate belong to the same tests with every problem as its own unit.
    same_sign_within and same_sign_between are the shares of the pairs of problems of one unit and of
    different units whose values have the same sign, without the problems with the value zero
selection.csv, scores of all candidates of the released settings and of the other optimizers on the
    development problems
draws.csv, the choice of the settings repeated for DRAWS random draws of the development problems
environments.csv, runs repeated in changed numerical environments against runs_released.csv. The
    objectives are compared relative to max(1, |f|) with f from runs_released.csv. The counter
    used for the runs of OTHER_RULE treated failed evaluations differently; their runs with a failed
    evaluation in runs_released.csv are not compared
effort.csv, one row per problem and budget (1,000, 10,000 and the suite budget) for the released
    settings: generations, final step scale and the share of the evaluations used for each purpose
local_search_summary.csv, one row per search of ``evaluation.diagnosis`` and problem: effect of the
    search from the best designs of the runs. The repairs start from infeasible designs only
success_by_step_summary.csv, one row per problem and step size: mean share of the copies of the best
    design that rank above it
scaled_constraints_summary.csv, one row per problem without equality constraints: the runs with scaled
    constraints of ``evaluation.diagnosis`` (after) against the runs of the released settings with the
    same random numbers (before) at 100,000 evaluations, counted as wins, ties and losses of the scaled
    constraints, with a two-sided exact sign test, which leaves out the ties, and Holm's correction over
    the problems. The last row, "all", counts the runs of all these problems, and its p belongs to the
    signed-rank test over them. No two of them belong to one entry of SHARED_MODELS

Usage, from the clonalopt folder:
    python -m evaluation.summarize
"""

import argparse
import csv
import sys
from collections import defaultdict
from itertools import combinations
from math import comb

from .runner import RESULTS, read_rows  # sets the thread variables before NumPy loads

import numpy as np
from scipy import stats

import rwcop

from . import protocol as P

SUCCESS = 1e-8
TIE = 1e-6
DRAWS = 10_000
REPEATED = 10
LARGER_POPULATIONS = (50, 100)
OTHER_RULE = {"other-computer"}
ZERO_CONSTRAINTS = {31}
SIZE_CLASSES = (("2 to 5 variables", 2, 5), ("6 to 10 variables", 6, 10), ("11 to 30 variables", 11, 30),
                ("31 to 158 variables", 31, 158))
PROBLEMS = {p.number: p for p in rwcop.all_problems()}
ROUNDED = {8: 1, 9: 1, 10: 1, 11: 2, 12: 4, 13: 2, 14: 3, 18: 2, 22: 9, 26: 22, 28: 1, 30: 2}
"""Number of variables that the official code rounds, by problem (checked in paper/scripts/make_tables.py)."""
POWER_SYSTEMS = tuple(k for k, p in PROBLEMS.items() if p.category == "power system")
SHARED_MODELS = ((35, 36), (37, 38, 39), (40, 42, 43), (45, 46, 47, 48, 49, 50), (51, 52, 53, 54), (55, 56, 57))
"""Problems that ``rwcop`` computes with one model and different data or objectives. A method tends to succeed or
fail on all problems of a group, so the tests over problems count each group as one unit."""
REFERENCE = {k: P.reference_value(p) for k, p in PROBLEMS.items()}
WEIGHTS = ((10, 0.008), (30, 0.016), (50, 0.024), (150, 0.032), (float("inf"), 0.040))
"""Weight of a problem in the performance measure, by the largest number of variables."""


def write(name, rows):
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def outcomes(name, levels=None):
    """{label: {level: {problem: [(f, v) by run]}}} of a run file; level "end" is the end of the run."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    rows = read_rows(RESULTS / f"runs_{name}.csv")
    errors = [r for r in rows if r["status"] != "ok"]
    if errors:
        raise SystemExit(f"runs_{name}.csv holds {len(errors)} runs that ended with an error")
    for r in rows:
        for key in (levels or [k[2:] for k in r if k.startswith("f_")]):
            level = key if key == "end" else int(key)
            out[r["label"]][level][int(r["problem"])].append((float(r[f"f_{key}"]), float(r[f"v_{key}"])))
    return out


def ordered(runs):
    return sorted(runs, key=lambda r: (r[1], r[0]))


def gap(problem, run):
    return P.relative_gap(run[0], REFERENCE[problem]) if run[1] == 0.0 else None


def near(problem, run):
    g = gap(problem, run)
    return g is not None and g <= P.GAP_TOLERANCE


def median_run(runs):
    return ordered(runs)[(len(runs) - 1) // 2]


def holm(p_values):
    """p-values adjusted by Holm's step-down procedure."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted, largest = np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        largest = max(largest, min(1.0, (len(p) - i) * p[k]))
        adjusted[k] = largest
    return adjusted


def tied(runs):
    """The runs with the same objective for all feasible ones that are as good as the best (TIE)."""
    low = min((f for f, v in runs if v == 0.0), default=None)
    if low is None:
        return list(runs)
    limit = low + TIE * max(1.0, abs(low))
    return [(low, v) if v == 0.0 and f <= limit else (f, v) for f, v in runs]


def score(a, b):
    """Outcome score of run ``a`` against run ``b``: 1 for a win, 0.5 for a tie and 0 for a loss."""
    a, b = tied([a, b])
    return P.outcome_score(*a, *b)


def share_won(a, b):
    """Share of all pairs of runs won by the runs ``a``, a tie counting one half."""
    runs = tied(a + b)
    return float(np.mean([P.outcome_score(*x, *y) for x in runs[:len(a)] for y in runs[len(a):]]))


def rank_sum(a, b):
    """Two-sided Wilcoxon rank-sum test of two sets of runs under the feasibility rules."""
    runs = tied(a + b)
    ranks = P.pooled_ranks([f for f, _ in runs], [v for _, v in runs])
    x, y = ranks[:len(a)], ranks[len(a):]
    if np.all(ranks == ranks[0]):
        return 1.0
    return float(stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").pvalue)


def units(problems):
    """The unit of each problem in the tests over problems: the first problem with the same model."""
    first = {k: group[0] for group in SHARED_MODELS for k in group}
    return [first.get(k, k) for k in problems]


def same_sign(values, shared):
    """Shares of the pairs of problems of one unit and of different units whose values have the same sign."""
    signed = [(unit, value > 0) for unit, value in zip(shared, values, strict=True) if value != 0]
    pairs = {True: [], False: []}
    for (unit, sign), (other, other_sign) in combinations(signed, 2):
        pairs[unit == other].append(sign == other_sign)
    return tuple(float(np.mean(agree)) if agree else "" for agree in pairs.values())


def signed_rank(differences, units=None):
    """Two-sided Wilcoxon signed-rank test with the exact distribution of the sum of the ranks.

    Equal sizes share the mean of their ranks, and zero differences are ranked but do not enter the
    sum (Pratt). Each rank has the sign of its difference, and the signed ranks of a unit are added.
    ``units`` names the unit of each difference; without it, every difference is its own unit.
    Without a difference between the methods, the sum of a unit is positive or negative with
    probability one half, whatever the relations within the unit. The ranks are multiples of one
    half, and the distribution of twice the total of the positive sums follows by adding one unit
    after the other. Give whole numbers or multiples of one half, because rounding errors would
    separate equal differences.
    """
    d = np.asarray(differences, dtype=float)
    if np.any(2.0 * d != np.rint(2.0 * d)):
        raise ValueError("the differences must be multiples of one half")
    ranks = np.rint(2.0 * stats.rankdata(np.abs(d)) * np.sign(d)).astype(int)
    sums = defaultdict(int)
    for unit, rank in zip(range(len(d)) if units is None else units, ranks.tolist(), strict=True):
        sums[unit] += rank
    probability = np.ones(1)
    for size in map(abs, sums.values()):
        more = np.zeros(len(probability) + size)
        more[:len(probability)] += 0.5 * probability
        more[size:] += 0.5 * probability
        probability = more
    smaller = min(sum(s for s in sums.values() if s > 0), -sum(s for s in sums.values() if s < 0))
    return float(min(1.0, 2.0 * probability[:smaller + 1].sum()))


def majority_interval(counts, runs):
    """95 percent interval of the number of problems with a majority of successes when the runs of
    each problem are resampled with replacement; the distribution is computed exactly."""
    distribution = np.ones(1)
    for k in counts:
        p = float(stats.binom.sf(runs // 2, runs, k / runs))
        distribution = np.convolve(distribution, [1.0 - p, p])
    cumulative = np.cumsum(distribution)
    return int(np.searchsorted(cumulative, 0.025)), int(np.searchsorted(cumulative, 0.975))


def groups():
    """(group, name, problems) for the rows of totals.csv."""
    out = [("all", "all problems", list(PROBLEMS)),
           ("choice", "not used for the choice of the settings", list(P.OTHER_PROBLEMS)),
           ("choice", "development problems", list(P.DEVELOPMENT_PROBLEMS))]
    for category in dict.fromkeys(p.category for p in PROBLEMS.values()):
        out.append(("category", category, [k for k, p in PROBLEMS.items() if p.category == category]))
    for name, low, high in SIZE_CLASSES:
        out.append(("variables", name, [k for k, p in PROBLEMS.items() if low <= p.dimension <= high]))
    equalities = [k for k, p in PROBLEMS.items() if p.n_eq > 0 and k not in ZERO_CONSTRAINTS]
    out.append(("equality constraints", "none", [k for k in PROBLEMS if k not in equalities]))
    out.append(("equality constraints", "at least one", equalities))
    out.append(("rounded variables", "none", [k for k in PROBLEMS if k not in ROUNDED]))
    out.append(("rounded variables", "at least one", list(ROUNDED)))
    return out


def violated(problem, design):
    """Number of constraints violated by more than 1, by 0.01 to 1 and by less than 0.01."""
    e = PROBLEMS[problem].evaluate(np.array([[float(t) for t in design.split()]]))
    h = np.abs(e.h[0])
    amounts = np.concatenate([np.maximum(e.g[0], 0.0), np.where(h > rwcop.EQUALITY_TOLERANCE, h, 0.0)])
    return (int(np.sum(amounts > 1.0)), int(np.sum((amounts >= 0.01) & (amounts <= 1.0))),
            int(np.sum((amounts > 0.0) & (amounts < 0.01))))


def problem_rows(released, designs):
    """``designs`` is {(problem, run): {level: design}} for the levels with stored designs."""
    rows = []
    for k, p in PROBLEMS.items():
        for level in (*P.LEVELS, "end"):
            runs = ordered(released[level][k])
            feasible = [f for f, v in runs if v == 0.0]
            middle = median_run(runs)
            run = released[level][k].index(middle)
            counts = ("", "", "")
            if level in designs[k, run]:
                counts = violated(k, designs[k, run][level]) if middle[1] > 0.0 else (0, 0, 0)
            rows.append({
                "problem": p.id, "name": p.name, "category": p.category, "variables": p.dimension,
                "inequality": p.n_ineq, "equality": p.n_eq, "development": k in P.DEVELOPMENT_PROBLEMS,
                "budget": p.max_evaluations if level == "end" else level, "suite_budget": level == "end",
                "reference": REFERENCE[k], "runs": len(runs), "feasible_runs": len(feasible),
                "feasible_rate": len(feasible) / len(runs), "near_runs": sum(near(k, r) for r in runs),
                "success_runs": sum(f - REFERENCE[k] <= SUCCESS for f in feasible),
                "feasible_in_most_runs": 2 * len(feasible) > len(runs), "near_best_known": near(k, middle),
                "best_f": runs[0][0], "best_v": runs[0][1], "median_f": middle[0], "median_v": middle[1],
                "worst_f": runs[-1][0], "worst_v": runs[-1][1],
                "mean_f": float(np.mean(feasible)) if feasible else "",
                "std_f": float(np.std(feasible, ddof=1)) if len(feasible) > 1 else "",
                "mean_v": float(np.mean([v for _, v in runs])),
                "best_gap": "" if gap(k, runs[0]) is None else gap(k, runs[0]),
                "median_gap": "" if gap(k, middle) is None else gap(k, middle),
                "violated_over_1": counts[0], "violated_0.01_to_1": counts[1], "violated_below_0.01": counts[2],
            })
    return rows


def total_rows(methods):
    """``methods`` is {method: {level: {problem: runs}}}."""
    rows = []
    for method, by_level in methods.items():
        for level, by_problem in by_level.items():
            for group, name, members in groups():
                runs = {k: by_problem[k] for k in members}
                n = len(next(iter(runs.values())))
                feasible = [sum(v == 0.0 for _, v in r) for r in runs.values()]
                close = [sum(near(k, x) for x in r) for k, r in runs.items()]
                low_f, high_f = majority_interval(feasible, n)
                low_n, high_n = majority_interval(close, n)
                rows.append({
                    "method": method, "budget": "suite" if level == "end" else level, "group": group, "name": name,
                    "problems": len(members), "feasible_in_most_runs": sum(2 * c > n for c in feasible),
                    "feasible_low": low_f, "feasible_high": high_f,
                    "near_best_known": sum(near(k, median_run(r)) for k, r in runs.items()),
                    "near_low": low_n, "near_high": high_n,
                    "feasible_rate": float(np.mean(feasible)) / n, "near_rate": float(np.mean(close)) / n,
                })
    return rows


def at_least_one(successes, runs, drawn=REPEATED):
    """Probability of at least one success among ``drawn`` of the runs, drawn without replacement."""
    return 1.0 - comb(runs - successes, drawn) / comb(runs, drawn)


def repeated_rows(short_runs, long_runs):
    """The best of REPEATED short runs against one run with REPEATED times their budget."""
    rows = []
    for k, p in PROBLEMS.items():
        short, long = short_runs[k], long_runs[k]
        n = len(short)
        better, not_worse = [], []
        for r, run in enumerate(long):
            scores = [score(a, run) for i, a in enumerate(short) if i != r]
            better.append(at_least_one(scores.count(1.0), n - 1))
            not_worse.append(at_least_one(n - 1 - scores.count(0.0), n - 1))
        short_better, long_better = float(np.mean(better)), 1.0 - float(np.mean(not_worse))
        rows.append({
            "problem": p.id, "variables": p.dimension, "equality": p.n_eq,
            "short_runs_better": short_better, "long_run_better": long_better,
            "better": "equal" if abs(short_better - long_better) < 1e-9 else
                      "short runs" if short_better > long_better else "long run",
            "feasible_short_runs": at_least_one(sum(v == 0.0 for _, v in short), n),
            "feasible_long_run": sum(v == 0.0 for _, v in long) / n,
            "near_short_runs": at_least_one(sum(near(k, a) for a in short), n),
            "near_long_run": sum(near(k, a) for a in long) / n})
    return rows


def rank_totals(methods, level):
    """{method: [sum of the pooled ranks of its runs on each problem]} at one budget."""
    totals = {m: [] for m in methods}
    for k in PROBLEMS:
        runs = tied([r for m in methods for r in methods[m][level][k]])
        ranks = iter(P.pooled_ranks([f for f, _ in runs], [v for _, v in runs]))
        for m in methods:
            totals[m].append(sum(next(ranks) for _ in methods[m][level][k]))
    return {m: np.array(t) for m, t in totals.items()}


def comparison_rows(ours, others):
    rows = []
    for method, by_level in others.items():
        for level in P.LEVELS:
            block = []
            for k, p in PROBLEMS.items():
                a, b = ours[level][k], by_level[level][k]
                x, y = median_run(a), median_run(b)
                block.append({
                    "method": method, "budget": level, "problem": p.id, "variables": p.dimension, "equality": p.n_eq,
                    "clonalopt_feasible_runs": sum(v == 0.0 for _, v in a), "method_feasible_runs": sum(v == 0.0 for _, v in b),
                    "clonalopt_near_runs": sum(near(k, r) for r in a), "method_near_runs": sum(near(k, r) for r in b),
                    "clonalopt_near_best_known": near(k, x), "method_near_best_known": near(k, y),
                    "clonalopt_median_f": x[0], "clonalopt_median_v": x[1], "method_median_f": y[0], "method_median_v": y[1],
                    "share_won_by_clonalopt": share_won(a, b), "p": rank_sum(a, b)})
            for row, adjusted in zip(block, holm([r["p"] for r in block])):
                row["p_holm"] = float(adjusted)
                row["result"] = ("no significant difference" if adjusted > 0.05 else
                                 "clonalopt better" if row["share_won_by_clonalopt"] > 0.5 else "method better")
            rows += block
    return rows


def paired_scores(variant, base):
    """{problem: mean outcome score of the variant's runs against the paired runs of the base}."""
    return {k: float(np.mean([score(a, b) for a, b in zip(variant[k], base[k])])) for k in PROBLEMS}


def pairs_won(variant, base, members=PROBLEMS):
    """Pairs won minus pairs lost by the variant on each of the problems ``members``."""
    return [2.0 * sum(score(a, b) for a, b in zip(variant[k], base[k])) - len(base[k]) for k in members]


def control_rows(released, without):
    rows = []
    for level in P.LEVELS:
        block = []
        for k, p in PROBLEMS.items():
            scores = [score(a, b) for a, b in zip(released[level][k], without[level][k])]
            wins, losses = scores.count(1.0), scores.count(0.0)
            block.append({"budget": level, "problem": p.id, "development": k in P.DEVELOPMENT_PROBLEMS,
                          "wins": wins, "ties": scores.count(0.5), "losses": losses,
                          "p": float(stats.binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0})
        for row, adjusted in zip(block, holm([r["p"] for r in block])):
            row["p_holm"] = float(adjusted)
            row["result"] = ("no significant difference" if adjusted > 0.05 else
                             "control better" if row["wins"] > row["losses"] else "control worse")
        rows += block
    return rows


def variant_rows(variants, released):
    rows = []
    for source, by_label in variants.items():
        for label, by_level in by_label.items():
            for level in (x for x in by_level if x != "end"):
                scores = paired_scores(by_level[level], released[level])
                row = {"variant": label, "runs_file": f"runs_{source}.csv", "budget": level,
                       "feasible_in_most_runs": sum(2 * sum(v == 0.0 for _, v in r) > len(r) for r in by_level[level].values()),
                       "near_best_known": sum(near(k, median_run(r)) for k, r in by_level[level].items()),
                       "score": float(np.mean(list(scores.values()))),
                       "score_other_45": float(np.mean([scores[k] for k in P.OTHER_PROBLEMS]))}
                classes = [(name, [k for k, p in PROBLEMS.items() if low <= p.dimension <= high])
                           for name, low, high in SIZE_CLASSES]
                for name, members in [*classes, ("power systems", POWER_SYSTEMS)]:
                    row[f"feasible, {name}"] = sum(2 * sum(v == 0.0 for _, v in by_level[level][k]) > P.RUNS for k in members)
                    row[f"score, {name}"] = float(np.mean([scores[k] for k in members]))
                rows.append(row)
    return rows


def overall_rows(released, without, variants, others):
    """Tests over the problems, with the problems of a shared model as one unit and with every problem as
    its own unit. The tests of each experiment are corrected together."""
    rows = []

    def family(name, members, entries):
        shared = units(members)
        p = [signed_rank(values, shared) for *_, values in entries]
        separate = [signed_rank(values) for *_, values in entries]
        for (label, level, effect, values), *tests in zip(entries, p, holm(p), separate, holm(separate)):
            within, between = same_sign(values, shared)
            rows.append({"family": name, "comparison": label, "budget": level, "problems": len(members),
                         "units": len(set(shared)), "effect": effect,
                         **dict(zip(("p", "p_holm", "p_separate", "p_holm_separate"), map(float, tests))),
                         "same_sign_within": within, "same_sign_between": between})

    scores = {level: paired_scores(released[level], without[level]) for level in P.LEVELS}
    for name, members in (("step-size control, 45 other problems", P.OTHER_PROBLEMS),
                          ("step-size control, development problems", P.DEVELOPMENT_PROBLEMS)):
        family(name, members, [("control against no control", level, float(np.mean([scores[level][k] for k in members])),
                                pairs_won(released[level], without[level], members)) for level in P.LEVELS])
    for source, by_label in variants.items():
        family(f"changed settings ({source})", PROBLEMS,
               [(label, level, float(np.mean(list(paired_scores(by_level[level], released[level]).values()))),
                 pairs_won(by_level[level], released[level]))
                for level in sorted({x for v in by_label.values() for x in v if x != "end"}) for label, by_level in by_label.items()])
    entries = []
    for level in P.LEVELS:
        totals = rank_totals({"clonalopt": released, **others}, level)
        entries += [(m, level, float(np.mean(totals[m] - totals["clonalopt"])) / P.RUNS,
                     totals[m] - totals["clonalopt"]) for m in others]
    family("optimizers", PROBLEMS, entries)
    return rows


def competition_measure(methods, level, problems=PROBLEMS):
    """{method: performance measure of the rules of the suite} at one budget, over ``problems``.

    The best, the mean and the median result over the runs of a problem have the shares 0.5, 0.3 and
    0.2. A result with a violation gets the worst feasible objective among all methods plus its
    violation. The values of a problem are scaled from 0 for the lowest to 1 for the highest, and the
    problems are weighted by their size, with weights that add up to one. The objectives are used
    without the margin TIE. A value that is not finite counts as the highest, and equal values of all
    methods as 0; the rules leave these two cases open.
    """
    totals = dict.fromkeys(methods, 0.0)
    results = ((0.5, lambda runs: ordered(runs)[0]), (0.2, median_run),
               (0.3, lambda runs: (float(np.mean([f for f, _ in runs])), float(np.mean([v for _, v in runs])))))
    weights = {k: next(w for largest, w in WEIGHTS if PROBLEMS[k].dimension <= largest) for k in problems}
    for k in problems:
        weight = weights[k] / sum(weights.values())
        for share, result in results:
            values = {m: result(by_level[level][k]) for m, by_level in methods.items()}
            worst = max((f for f, v in values.values() if v == 0.0), default=0.0)
            adjusted = {m: f if v == 0.0 else worst + v for m, (f, v) in values.items()}
            finite = [a for a in adjusted.values() if np.isfinite(a)]
            low, span = min(finite, default=0.0), max(finite, default=0.0) - min(finite, default=0.0)
            for m, a in adjusted.items():
                totals[m] += share * weight * (1.0 if not np.isfinite(a) else (a - low) / span if span > 0.0 else 0.0)
    return totals


def rank_rows(released, others):
    methods, rows = {"clonalopt": released, **others}, []
    for level in P.LEVELS:
        measure = competition_measure(methods, level)
        rows += [{"budget": level, "method": m, "mean_rank": float(np.mean(r)) / P.RUNS, "competition_measure": measure[m]}
                 for m, r in rank_totals(methods, level).items()]
    return rows


def selection_rows(configurations, candidates):
    """Scores on the development problems, and the choice for clonalopt and the other optimizers."""
    rows = []

    def add(method, outcome):
        scores = {b: {k: P.problem_scores({a: outcome[a][b][k] for a in outcome}) for k in P.DEVELOPMENT_PROBLEMS}
                  for b in (P.SELECTION_BUDGET, P.TIE_BREAK_BUDGET)}
        chosen, overall = P.select(scores[P.SELECTION_BUDGET], scores[P.TIE_BREAK_BUDGET], P.DEVELOPMENT_PROBLEMS)
        for label in sorted(overall, key=overall.get):
            runs = outcome[label][P.SELECTION_BUDGET]
            rows.append({"method": method, "candidate": label, "score_10000": overall[label],
                         "score_1000": float(np.mean([scores[P.TIE_BREAK_BUDGET][k][label] for k in P.DEVELOPMENT_PROBLEMS])),
                         "development_problems_feasible_in_most_runs":
                             sum(2 * sum(v == 0.0 for _, v in runs[k]) > len(runs[k]) for k in P.DEVELOPMENT_PROBLEMS),
                         "chosen": label == chosen})

    add("clonalopt", {a: configurations[a] for a in P.CANDIDATES})
    for method, options in P.COMPARED_OPTIONS.items():
        if len(options) > 1:
            add(method, {a: candidates[a] for a in (P.options_label(method, o) for o in options)})
    return rows


def draw_rows(configurations):
    """How the choice of the settings depends on the draw of the development problems."""
    level = P.SELECTION_BUDGET
    outcome = {a: configurations[a] for a in P.CANDIDATES}
    scores = {b: {k: P.problem_scores({a: outcome[a][b][k] for a in outcome}) for k in PROBLEMS}
              for b in (level, P.TIE_BREAK_BUDGET)}
    labels = list(P.CANDIDATES)
    main = np.array([[scores[level][k][a] for a in labels] for k in PROBLEMS])
    tie = np.array([[scores[P.TIE_BREAK_BUDGET][k][a] for a in labels] for k in PROBLEMS])
    position = {k: i for i, k in enumerate(PROBLEMS)}
    solved = np.array([[2 * sum(v == 0.0 for _, v in outcome[a][level][k]) > P.DEVELOPMENT_RUNS for a in labels]
                       for k in PROBLEMS])
    released = labels.index(P.RELEASED)
    rng = np.random.default_rng(np.random.SeedSequence(P.STUDY_SEED, spawn_key=(0, 1)))
    found = defaultdict(list)
    for _ in range(DRAWS):
        chosen_problems = [position[k] for k in P.draw_development_problems(rng)]
        rest = np.setdiff1d(np.arange(len(PROBLEMS)), chosen_problems)
        a, b = main[chosen_problems].mean(axis=0), tie[chosen_problems].mean(axis=0)
        choice = min(range(len(labels)), key=lambda j: (a[j], b[j], labels[j]))
        found[choice].append((solved[rest, choice].sum(), solved[rest, released].sum(),
                              main[rest, choice].mean() - main[rest].mean(axis=0).min()))
    rows = []
    for choice in sorted(found, key=lambda j: -len(found[j])):
        values = np.array(found[choice], dtype=float)
        rows.append({"chosen": labels[choice], "released": choice == released, "draws": len(values),
                     "share_of_draws": len(values) / DRAWS, "score_on_all_problems": float(main[:, choice].mean()),
                     "mean_feasible_of_other_45": float(values[:, 0].mean()),
                     "mean_feasible_of_other_45_released": float(values[:, 1].mean()),
                     "mean_score_above_best_of_other_45": float(values[:, 2].mean())})
    return rows


def environment_rows(released_file, released):
    failed = {(int(r["problem"]), int(r["run"])) for r in released_file if int(r["failed"]) > 0}
    rows = []
    for path in sorted(RESULTS.glob("runs_environment_*.csv")):
        name = path.stem.replace("runs_environment_", "")
        other = outcomes(f"environment_{name}")["released"]
        for level in (x for x in P.LEVELS if x in other):
            pairs = [(k, r, a, b) for k in PROBLEMS for r, (a, b) in enumerate(zip(released[level][k], other[level][k]))]
            kept = [q for q in pairs if name not in OTHER_RULE or (q[0], q[1]) not in failed]
            both = [abs(a[0] - b[0]) / max(1.0, abs(a[0])) for _, _, a, b in kept if a[1] == b[1] == 0.0]
            majority = [[2 * sum(v == 0.0 for _, v in x[level][k]) > P.RUNS for k in PROBLEMS] for x in (released, other)]
            rows.append({
                "environment": name, "budget": level, "runs": len(pairs), "runs_compared": len(kept),
                "identical": sum(a == b for _, _, a, b in kept), "same_feasibility": sum((a[1] == 0.0) == (b[1] == 0.0) for _, _, a, b in kept),
                "both_feasible": len(both), "objective_within_1e-6": sum(d <= 1e-6 for d in both),
                "objective_within_0.01": sum(d <= 0.01 for d in both),
                "feasible_in_most_runs": sum(majority[1]), "feasible_in_most_runs_released": sum(majority[0]),
                "near_best_known": sum(near(k, median_run(other[level][k])) for k in PROBLEMS),
                "near_best_known_released": sum(near(k, median_run(released[level][k])) for k in PROBLEMS),
                "problems_with_another_majority": " ".join(PROBLEMS[k].id for k, x, y in zip(PROBLEMS, *majority) if x != y),
                "RC06_feasible_runs": sum(v == 0.0 for _, v in other[level][6])})
    return rows


def check_short_runs(short, released):
    """No setting depends on the budget, so a short run must equal the record of the longer run."""
    pairs = [(a, b) for level in (P.TIE_BREAK_BUDGET, P.SELECTION_BUDGET) for k in PROBLEMS
             for a, b in zip(short[f"budget-{level}"]["end"][k], released[level][k])]
    different = sum(a != b for a, b in pairs)
    if different:
        raise SystemExit(f"{different} of {len(pairs)} short runs differ from the records of the longer runs")
    print(f"runs_short.csv: {len(pairs)} runs equal the records of the longer runs")


def effort_rows(released_file, short_file):
    rows = []
    for k, p in PROBLEMS.items():
        for level in (P.TIE_BREAK_BUDGET, P.SELECTION_BUDGET, "suite"):
            source = released_file if level == "suite" else [r for r in short_file if r["label"] == f"budget-{level}"]
            runs = [r for r in source if int(r["problem"]) == k]
            used = np.array([int(r["used"]) for r in runs], dtype=float)
            row = {"problem": p.id, "variables": p.dimension, "inequality": p.n_ineq, "equality": p.n_eq,
                   "budget": p.max_evaluations if level == "suite" else level, "suite_budget": level == "suite",
                   "median_generations": float(np.median([int(r["generations"]) for r in runs])),
                   "median_scale": float(np.median([float(r["scale"]) for r in runs])),
                   "failed_share": float(np.mean([int(r["failed"]) for r in runs] / used))}
            for purpose in ("initial", "clones", "gradients", "repair", "newcomers"):
                row[f"{purpose}_share"] = float(np.mean([int(r[purpose]) for r in runs] / used))
            rows.append(row)
    return rows


def success_rows(name="success_by_step.csv"):
    """Mean share of better copies over the runs of each problem and step size."""
    records = defaultdict(list)
    for r in read_rows(RESULTS / name):
        records[int(r["problem"]), r["step"]].append(int(r["better"]))
    return [{"problem": f"RC{k:02d}", "step": step, "runs": len(better), "better_share": float(np.mean(better)) / 100.0}
            for (k, step), better in records.items()]


def local_rows():
    records = defaultdict(list)
    for r in read_rows(RESULTS / "local_search.csv"):
        records[r["search"], int(r["problem"])].append({n: float(v) if v else None for n, v in r.items() if n != "search"})
    rows = []
    for (search, k), runs in records.items():
        p = PROBLEMS[k]
        infeasible = [r for r in runs if r["v_before"] > 0.0]
        before = [near(k, (r["f_before"], r["v_before"])) for r in runs]
        after = [near(k, (r["f_after"], r["v_after"])) for r in runs]
        ratios = [r["gradient_ratio"] for r in runs if r["gradient_ratio"] is not None]
        improved = [r for r in runs if r["v_before"] == 0.0
                    and r["f_before"] - r["f_after"] > P.GAP_TOLERANCE * max(1.0, abs(REFERENCE[k]))]
        rows.append({"search": search, "problem": p.id, "variables": p.dimension, "equality": p.n_eq, "runs": len(runs),
                     "infeasible_before": len(infeasible), "infeasible_after": sum(r["v_after"] > 0.0 for r in runs),
                     "median_v_of_infeasible_before": float(np.median([r["v_before"] for r in infeasible])) if infeasible else "",
                     "near_before": sum(before), "near_after": sum(after),
                     "feasible_runs_improved_by_more_than_0.01": len(improved),
                     "median_evaluations": float(np.median([r["evaluations"] for r in runs])),
                     "median_distance": float(np.median([r["distance"] for r in runs])),
                     "median_gradient_ratio": float(np.median(ratios)) if ratios else "",
                     "runs_with_dependent_equalities": sum(r["dependent"] > 0 for r in runs),
                     "runs_with_jumps": sum(r["jumps"] > 0 for r in runs)})
    return rows


def scaled_rows(released):
    """Runs with scaled inequality constraints against the paired runs of the released settings."""
    base, scaled = released[100_000], defaultdict(list)
    for r in read_rows(RESULTS / "scaled_constraints.csv"):
        scaled[int(r["problem"])].append((float(r["f"]), float(r["v"])))
    rows = []
    for k, runs in scaled.items():
        scores = [score(a, b) for a, b in zip(runs, base[k])]
        wins, losses = scores.count(1.0), scores.count(0.0)
        row = {"problem": PROBLEMS[k].id, "runs": len(runs)}
        for name, chosen in (("before", base[k]), ("after", runs)):
            row[f"feasible_{name}"] = sum(v == 0.0 for _, v in chosen)
            row[f"near_{name}"] = sum(near(k, r) for r in chosen)
            middle = gap(k, median_run(chosen))
            row[f"median_gap_{name}"] = "" if middle is None else middle
        rows.append({**row, "wins": wins, "ties": scores.count(0.5), "losses": losses,
                     "p": float(stats.binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0})
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = float(adjusted)
    counts = [name for name in rows[0] if name not in ("problem", "median_gap_before", "median_gap_after", "p", "p_holm")]
    rows.append({"problem": "all", **{name: sum(r[name] for r in rows) for name in counts},
                 "median_gap_before": "", "median_gap_after": "", "p": signed_rank(pairs_won(scaled, base, scaled)), "p_holm": ""})
    return rows


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    released_file = read_rows(RESULTS / "runs_released.csv")
    released = outcomes("released")["released"]
    without = outcomes("control")["adaptive-off"]
    others = {label: {x: runs for x, runs in by_level.items() if x != "end"} for label, by_level in outcomes("comparison").items()}
    variants = {name: outcomes(name) for name in ("settings", "populations", "elements")}
    configurations = outcomes("configurations")
    check_short_runs(outcomes("short"), released)
    designs = {(int(r["problem"]), int(r["run"])): {100_000: r["design_100000"], "end": r["design_end"]} for r in released_file}
    write("problems.csv", problem_rows(released, designs))
    write("totals.csv", total_rows({"clonalopt": released, **others}))
    short, long = P.SELECTION_BUDGET, REPEATED * P.SELECTION_BUDGET
    write("repeated_runs.csv", repeated_rows(released[short], released[long]))
    write("repeated_populations.csv", [
        {"antibodies": n, **row} for n in LARGER_POPULATIONS
        for row in repeated_rows(released[short], variants["populations"][f"population-{n}"][long])])
    write("comparison.csv", comparison_rows(released, others))
    write("ranks.csv", rank_rows(released, others))
    write("control.csv", control_rows(released, without))
    write("variants.csv", variant_rows(variants, released))
    write("overall.csv", overall_rows(released, without, variants, others))
    write("selection.csv", selection_rows(configurations, outcomes("candidates")))
    write("draws.csv", draw_rows(configurations))
    write("environments.csv", environment_rows(released_file, released))
    write("effort.csv", effort_rows(released_file, read_rows(RESULTS / "runs_short.csv")))
    write("local_search_summary.csv", local_rows())
    write("success_by_step_summary.csv", success_rows())
    write("scaled_constraints_summary.csv", scaled_rows(released))


if __name__ == "__main__":
    sys.exit(main())
