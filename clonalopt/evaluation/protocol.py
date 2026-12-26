# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Rules of the study: random streams, problems, configurations, budgets and scores.

Everything that has to be decided before a run is decided here, so that no choice depends on a
result except the two selections described below, which use the development problems only.

Random streams
    Run r of problem k uses numpy.random.default_rng(SeedSequence(STUDY_SEED, spawn_key=(k, r))).
    The other optimizers of the comparison use spawn_key=(k, r, m) with their number m in
    COMPARED_METHODS, so that their runs are independent of the runs of clonalopt. Variants of
    clonalopt use the stream of clonalopt, so that run r of a variant and run r of the released
    settings start from the same random designs and form a pair.

Development problems
    Two problems per category, drawn without replacement with the stream
    SeedSequence(STUDY_SEED, spawn_key=(0,)), categories taken in alphabetical order and problem
    numbers in increasing order (``draw_development_problems``). Settings of all methods are
    chosen on these 12 problems only. Results on the other 45 problems are reported separately.

Choice of the released settings (``select``)
    A configuration is (cloning rule, population N, clone factor beta, decay rho, repair steps,
    step-size control); the other settings keep their defaults. Each configuration has
    DEVELOPMENT_RUNS runs per problem of 10,000 evaluations, and the best design is recorded after
    1,000 evaluations as well. For one problem and budget, the runs of all configurations are
    pooled and ranked under the feasibility rules (rank 1 = best, ties share the mean rank). The
    score of a configuration on the problem is the mean rank of its runs, and its overall score is
    the mean of these scores over the development problems, each problem weighted equally. The
    configuration with the lowest overall score at 10,000 evaluations is chosen; ties are broken
    by the score at 1,000 evaluations and then by the label.

    The configurations were examined in four rounds, all on the development problems only and
    before any run on the other 45 problems. Round 1: equal cloning, N = 50, beta = 0.1 and rho in
    {2.5, 5, 10, 20}, with and without the step-size control. Round 2: rho in {0, 1} with the
    control, added because round 1 chose the smallest rho of its grid. Round 3: proportional
    cloning and smaller populations with the control, added because the chosen configuration of
    round 2 reached a feasible design on only 5 of the 12 development problems at 10,000
    evaluations; beta is set so that a generation creates about 5 N clones under either cloning
    rule. Round 4: gradient-based repair with at most 3, 6 or 10 repair steps, added to the chosen
    configuration of round 3 because none of the seven development problems with equality
    constraints had reached a feasible design. The rule above is applied to the union of the
    configurations with the control. Round 5, the chosen configuration without the control, was
    added after the settings had been released and takes no part in the choice.

    The file runs_configurations.csv holds the runs of all configurations on all 57 problems. The
    choice uses its 12 development problems. The other 45 problems were added after the release to
    find out how much the choice depends on the draw of the development problems
    (``evaluation.summarize``).

Choice of the settings of the other optimizers
    The same rule, runs, budgets and problems. The candidates of round 1 include the defaults of the
    library. When the chosen value of a numerical option was the smallest or the largest of its
    candidates, the next round added the next value beyond it, alone and together with the other
    extended option. Round 3 of differential evolution repeated its candidates of round 1 with a
    second treatment of the constraints (``methods.run_de``). With the first one, the best candidate
    had accepted 1 of 406,670 new designs on RC07, RC34, RC47 and RC50. The candidates of SLSQP
    scale its functions (``methods.local_search``). They were added when its runs with the defaults
    of SciPy were known, because without scaling it stopped early on linear problems whose objective
    is much larger than their constraints. There are at most four rounds, as many as for clonalopt,
    and the choice is made from the candidates of all rounds (COMPARED_ROUNDS). In the end every
    chosen value was inside its range or, for the ranking probability of ISRES and the tolerance of
    differential evolution, at its limit of zero.

Budgets and records
    RUNS runs per problem. The best design is recorded at the evaluation counts in LEVELS and, for
    the released settings, at the budget that the rules of the suite allow for the problem
    (100,000 for the 27 problems with at most 10 variables, up to 1,000,000 for the others). No
    setting of clonalopt depends on the budget, so the record at a level equals the result of a
    run that stops there.

Measures
    Feasible in most runs: more than half of the runs hold a feasible design. Near the best known
    value: the median run (runs ordered by the feasibility rules) is feasible and
    (f - f_ref) / max(1, |f_ref|) <= GAP_TOLERANCE, a one-sided margin above the reference. f_ref
    is the best known value listed with the suite, except where ``clonalopt.references`` replaces it.
"""

from collections import defaultdict

import numpy as np

import rwcop

from clonalopt.references import reference_value, relative_gap  # noqa: F401  (used by the scripts)

STUDY_SEED = 20261128
RUNS = 25
LEVELS = (1_000, 10_000, 100_000)
GAP_TOLERANCE = 0.01

ALL_PROBLEMS = tuple(range(1, 58))
DEVELOPMENT_PROBLEMS = (5, 7, 12, 13, 18, 31, 34, 44, 47, 50, 51, 52)
OTHER_PROBLEMS = tuple(k for k in ALL_PROBLEMS if k not in DEVELOPMENT_PROBLEMS)
DEVELOPMENT_RUNS = 11
SELECTION_BUDGET = 10_000
TIE_BREAK_BUDGET = 1_000


def _configuration(cloning, population, clone_factor, decay, repair_steps=0, adaptive=True):
    return dict(cloning=cloning, population=population, clone_factor=clone_factor, decay=decay,
                repair_steps=repair_steps, adaptive=adaptive)


ROUNDS = {
    1: [_configuration("equal", 50, 0.1, rho, adaptive=a) for a in (True, False) for rho in (2.5, 5.0, 10.0, 20.0)],
    2: [_configuration("equal", 50, 0.1, rho) for rho in (0.0, 1.0)],
    3: [_configuration(cloning, n, beta, rho)
        for cloning, sizes in (("equal", ((10, 0.5), (20, 0.25))),
                               ("proportional", ((10, 1.71), (20, 1.39), (50, 1.11))))
        for n, beta in sizes for rho in (1.0, 2.5)],
    4: [_configuration("proportional", 20, 1.39, 1.0, steps) for steps in (3, 6, 10)],
    5: [_configuration("proportional", 20, 1.39, 1.0, 6, adaptive=False)],
}
"""Configurations of clonalopt by round (see the module docstring)."""


def configuration_label(c):
    label = f"{c['cloning']}-N{c['population']}-beta{c['clone_factor']:g}-rho{c['decay']:g}-repair{c['repair_steps']}"
    return label if c["adaptive"] else label + "-fixed"


CONFIGURATIONS = {configuration_label(c): c for number in ROUNDS for c in ROUNDS[number]}
CANDIDATES = tuple(label for number in (1, 2, 3, 4) for label in map(configuration_label, ROUNDS[number])
                   if CONFIGURATIONS[label]["adaptive"])
"""Labels among which the released settings were chosen."""

RELEASED = "proportional-N20-beta1.39-rho1-repair6"

VARIANTS = {
    "population-10": {"population": 10}, "population-50": {"population": 50}, "population-100": {"population": 100},
    "clone_factor-0.7": {"clone_factor": 0.7}, "clone_factor-2.8": {"clone_factor": 2.8},
    "cloning-equal": {"cloning": "equal", "clone_factor": 0.25},
    "decay-0": {"decay": 0.0}, "decay-2.5": {"decay": 2.5}, "decay-5": {"decay": 5.0},
    "newcomer_share-0": {"newcomer_share": 0.0}, "newcomer_share-0.2": {"newcomer_share": 0.2},
    "adaptive-off": {"adaptive": False},
    "target_success-0.1": {"target_success": 0.1}, "target_success-0.3": {"target_success": 0.3},
    "step_factor-1.1": {"step_factor": 1.1}, "step_factor-1.6": {"step_factor": 1.6},
    "repair_steps-0": {"repair_steps": 0}, "repair_steps-3": {"repair_steps": 3}, "repair_steps-10": {"repair_steps": 10},
    "clonal-elements-off": {"cloning": "equal", "clone_factor": 0.25, "decay": 0.0, "newcomer_share": 0.0},
}
"""One setting changed at a time, and a last variant without rank-proportional copies, smaller steps
for better designs and newcomers. Equal cloning uses beta = 0.25, which gives 100 clones per
generation instead of 101."""

LARGER_POPULATIONS = ("population-50", "population-100")
"""Variants that are also run with 100,000 evaluations."""

COMPARED_METHODS = {"es": 1, "de": 2, "isres": 3, "cmaes": 4, "slsqp": 5, "random": 6}
"""Methods compared with clonalopt (``evaluation.methods``) and their numbers in the random streams."""

DE_OPTIONS = [dict(strategy=s, popsize=n, recombination=cr, tolerance=t)
              for s in ("best1bin", "rand1bin", "currenttobest1bin") for n in (15, 5, 2) for cr in (0.7, 0.9)
              for t in (0.01, 1e-6, 0.0)]

SLSQP_OPTIONS = [dict(scaling=s, gradient=g, tolerance=t) for s in ("objective", "all") for g in (100.0, 10.0, 1.0)
                 for t in (1e-6, 1e-9)]

COMPARED_ROUNDS = {
    1: {
        "es": [dict(population=n, offspring=m, repair_steps=k, restarts=True)
               for n in (10, 20, 50) for m in (5, 7) for k in (3, 6, 10)],
        "de": DE_OPTIONS,
        "isres": [dict(offspring=n, ranking_probability=p) for n in (200, 100, 50, 400) for p in (0.45, 0.3)],
        "cmaes": [dict(handling=h, step=s, population=n)
                  for h in ("lagrangian", "penalty") for s in (0.25, 0.1, 0.5) for n in (1.0, 2.0)],
        "slsqp": [{}, dict(tolerance=1e-9), *SLSQP_OPTIONS],
        "random": [{}],
    },
    2: {
        "es": [dict(population=n, offspring=m, repair_steps=k, restarts=True)
               for n in (10, 5) for m in (5, 3) for k in (10, 15) if (n, m, k) != (10, 5, 10)],
        "de": [dict(strategy="best1bin", popsize=5, recombination=0.5, tolerance=0.0)],
        "isres": [dict(offspring=n, ranking_probability=p) for n, p in ((25, 0.3), (50, 0.15), (25, 0.15))],
        "cmaes": [dict(handling="penalty", step=s, population=n) for s, n in ((0.05, 2.0), (0.1, 4.0), (0.05, 4.0))],
        "slsqp": [dict(scaling="objective", gradient=10.0, tolerance=1e-12)],
    },
    3: {
        "es": [dict(population=10, offspring=5, repair_steps=20, restarts=True)],
        "de": [dict(options, handling="mean") for options in DE_OPTIONS],
        "isres": [dict(offspring=50, ranking_probability=0.0)],
        "slsqp": [dict(scaling="objective", gradient=10.0, tolerance=1e-15)],
    },
    4: {
        "de": [dict(strategy="currenttobest1bin", popsize=n, recombination=cr, tolerance=0.0, handling="mean")
               for n, cr in ((1, 0.7), (2, 0.5), (1, 0.5))],
    },
}
"""Candidate options of the other optimizers by round (see the module docstring), the defaults of
each library first."""

COMPARED_OPTIONS = {method: [options for number in COMPARED_ROUNDS for options in COMPARED_ROUNDS[number].get(method, [])]
                    for method in COMPARED_METHODS}


def options_label(method, options):
    return " ".join([method] + [f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in options.items()])


def run_stream(problem_number, run, method=None):
    """Random stream of run ``run`` on problem ``problem_number`` (see the module docstring)."""
    key = (problem_number, run) if method in (None, "clonalopt") else (problem_number, run, COMPARED_METHODS[method])
    return np.random.default_rng(np.random.SeedSequence(STUDY_SEED, spawn_key=key))


def draw_development_problems(rng=None):
    """Two problems per category from the fixed random stream (see the module docstring) or ``rng``."""
    if rng is None:
        rng = np.random.default_rng(np.random.SeedSequence(STUDY_SEED, spawn_key=(0,)))
    by_category = defaultdict(list)
    for p in rwcop.all_problems():
        by_category[p.category].append(p.number)
    chosen = []
    for category in sorted(by_category):
        numbers = sorted(by_category[category])
        chosen.extend(sorted(int(k) for k in rng.choice(numbers, size=2, replace=False)))
    return tuple(sorted(chosen))


def pooled_ranks(f, v):
    """Ranks (1 = best) of runs under the feasibility rules; equal (violation, f) pairs share
    the mean of their ranks."""
    f, v = np.asarray(f, dtype=float), np.asarray(v, dtype=float)
    order = np.lexsort((f, v))
    ranks = np.empty(len(f), dtype=float)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]] and f[order[j + 1]] == f[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def outcome_score(f_a, v_a, f_b, v_b):
    """1 when outcome a is better than b under the feasibility rules, 0.5 for a tie, else 0."""
    if v_a < v_b or (v_a == v_b and f_a < f_b):
        return 1.0
    return 0.5 if v_a == v_b and f_a == f_b else 0.0


def problem_scores(outcomes):
    """{label: mean pooled rank} for one problem from {label: [(f, violation), ...]}."""
    labels = np.array([label for label, runs in outcomes.items() for _ in runs])
    ranks = pooled_ranks([f for runs in outcomes.values() for f, _ in runs],
                         [v for runs in outcomes.values() for _, v in runs])
    return {label: float(ranks[labels == label].mean()) for label in outcomes}


def select(scores, tie_scores, problems):
    """(chosen label, {label: overall score}) under the selection rule.

    ``scores`` and ``tie_scores`` map each problem to {label: score} at the two budgets.
    """
    labels = list(next(iter(scores.values())))
    overall = {a: float(np.mean([scores[k][a] for k in problems])) for a in labels}
    tie = {a: float(np.mean([tie_scores[k][a] for k in problems])) for a in labels}
    return min(labels, key=lambda a: (overall[a], tie[a], a)), overall
