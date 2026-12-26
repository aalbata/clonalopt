# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Tables and quoted numbers of the clonalopt paper, computed from the result files.

Writes to the paper folder, the parent of this script's folder:
    tables/*.tex    the tables of the paper and its supplement, as LaTeX tabular environments or, for
                    tables longer than a page, as rows
    numbers.csv     numbers quoted in the text: name, value and the file it comes from

Inputs are files of this repository: clonalopt/evaluation/results, clonalopt/src/clonalopt/data,
rwcop/tools/output, rwcop/tests/data/reference and the records of the two examples in figures/.

Usage, from the paper folder, after evaluation.summarize, evaluation.robustness and scripts/figures.py:
    python scripts/make_tables.py
"""

import csv
import gzip
import io
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path[:0] = [str(ROOT / "rwcop" / "src"), str(ROOT / "clonalopt" / "src"), str(ROOT / "clonalopt")]

import rwcop  # noqa: E402
from rwcop import official_data  # noqa: E402
from rwcop.problems.rc45_50 import HARMONIC_ORDERS, SIGNS_3_LEVEL  # noqa: E402

from clonalopt import Settings, rc_ladder  # noqa: E402
from clonalopt import algorithm as alg  # noqa: E402
from clonalopt.references import REFERENCE_OVERRIDES, reference_value  # noqa: E402
from evaluation import protocol as P  # noqa: E402
from evaluation.competition import LEFT_OUT  # noqa: E402
from evaluation.summarize import LARGER_POPULATIONS, REPEATED, ROUNDED as ROUNDED_VARIABLES, ZERO_CONSTRAINTS, groups  # noqa: E402

RESULTS = ROOT / "clonalopt" / "evaluation" / "results"
CHECKS = ROOT / "rwcop" / "tools" / "output"
REFERENCE = ROOT / "rwcop" / "tests" / "data" / "reference"
TABLES = PAPER / "tables"

CATEGORIES = {
    "industrial chemical process": ("Chemical processes", "chemical"),
    "process synthesis and design": ("Process synthesis and design", "process"),
    "mechanical engineering": ("Mechanical design", "mechanical"),
    "power system": ("Power systems", "power"),
    "power electronics": ("Power electronics", "electronics"),
    "livestock feed ration": ("Livestock feed rations", "feed"),
}
METHODS = {
    "clonalopt": ("clonalopt", "clonalopt"),
    "es": (r"Evolution strategy with repair", "es"),
    "de": ("Differential evolution (SciPy)", "de"),
    "isres": ("ISRES (pymoo)", "isres"),
    "cmaes": ("CMA-ES (pycma)", "cmaes"),
    "slsqp": ("SLSQP, repeated starts (SciPy)", "slsqp"),
    "random": ("Random search", "random"),
}
SHORT = {"clonalopt": "clonalopt", "es": "ES", "de": "DE", "isres": "ISRES", "cmaes": "CMA-ES", "slsqp": "SLSQP",
         "random": "Random"}
GROUPS = {("all", "all problems"): "all", ("choice", "not used for the choice of the settings"): "other45",
          ("choice", "development problems"): "dev12", ("equality constraints", "none"): "no_equality",
          ("equality constraints", "at least one"): "equality", ("rounded variables", "none"): "continuous",
          ("rounded variables", "at least one"): "rounded",
          **{("category", name): short for name, (_, short) in CATEGORIES.items()},
          **{("variables", f"{a} to {b} variables"): f"d{a}_{b}" for a, b in ((2, 5), (6, 10), (11, 30), (31, 158))}}
"""{(group, name) in totals.csv: short name in numbers.csv}"""
BUDGETS = {"1000": "1k", "10000": "10k", "100000": "100k", "suite": "suite"}
PROBLEMS = {p.id: p for p in rwcop.all_problems()}
ROUNDED = {f"RC{k:02d}": n for k, n in ROUNDED_VARIABLES.items()}
"""Number of variables that the official code rounds (checked by ``rounded_variables``)."""

numbers = {}


def put(name, value, source):
    if name in numbers:
        raise ValueError(f"{name} is defined twice")
    numbers[name] = (str(value), source)


def read(name):
    with open(RESULTS / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def record(name):
    """Rows of a stored check of the problem library against the official code."""
    with open(CHECKS / name, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write(name, lines):
    TABLES.mkdir(exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def tabular(columns, head, rows):
    return [f"\\begin{{tabular}}{{{columns}}}", r"\toprule", *head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]


def row(*cells):
    return " & ".join(str(c) for c in cells) + r" \\"


def listing(names):
    """a, b and c"""
    names = list(names)
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else "".join(names)


def thousands(n):
    return f"{int(n):,}"


def power(x, digits=2):
    """x as m x 10^e with ``digits`` significant digits."""
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def value(v, digits=6):
    """Plain digits for moderate magnitudes, otherwise m x 10^e with at most two digits."""
    if v == 0:
        return "0"
    if 1e-3 <= abs(v) < 1e7:
        text = f"{v:.0f}" if abs(v) >= 1e6 else f"{v:.{digits}g}"
        return f"${text}$" if v < 0 else text
    return power(v, min(digits, 2))


def optional(text, form):
    return "--" if text == "" else form(float(text))


def p_value(p):
    return r"$<0.001$" if p < 0.001 else f"{p:.3f}"


def escape(text):
    return re.sub(r"([&%_#$])", r"\\\1", text)


def boolean(text):
    return text == "True"


# --- the problem library -----------------------------------------------------------------------

def rounded_variables():
    """Number of variables that act on a problem only in steps, found by small and large changes."""
    rng = np.random.default_rng(7)
    found = {}
    for p in PROBLEMS.values():
        n, span = 60, p.upper - p.lower
        x = p.lower + rng.random((n, p.dimension)) * span

        def outputs(z):
            e = p.evaluate(z)
            return np.column_stack([e.f, e.g, e.h])

        with np.errstate(all="ignore"):
            base, count = outputs(x), 0
            for j in range(p.dimension):
                small, large = x.copy(), x.copy()
                small[:, j] += np.where(small[:, j] + alg.DIFFERENCE_STEP * span[j] <= p.upper[j], 1, -1) * alg.DIFFERENCE_STEP * span[j]
                large[:, j] = p.lower[j] + rng.random(n) * span[j]
                moved = [np.any(~((a == base) | (np.isnan(a) & np.isnan(base))), axis=1).mean() for a in (outputs(small), outputs(large))]
                count += moved[0] < 0.02 and moved[1] > 0
        if count:
            found[p.id] = count
    return found


def marks(p):
    """Letters of the notes below the per-problem tables."""
    letters = "*" if p.number in P.DEVELOPMENT_PROBLEMS else ""
    letters += {17: "a", 21: "a", 31: "a", 44: "a", 22: "b", 51: "d"}.get(p.number, "c" if p.number in REFERENCE_OVERRIDES else "")
    return f"{p.id}\\textsuperscript{{{letters}}}" if letters else p.id


def rounding_share():
    """Percentage of random designs of RC30 whose seventh constraint, a difference of two equal terms, is
    computed as positive because of rounding errors."""
    p = PROBLEMS["RC30"]
    rng = np.random.default_rng(7)
    g = p.evaluate(p.lower + rng.random((100_000, p.dimension)) * (p.upper - p.lower)).g[:, 6]
    if np.abs(g).max() > 1e-6:
        raise SystemExit("the seventh constraint of RC30 is not zero")
    return 100 * float(np.mean(g > 0.0))


def lowest_objective(number):
    """Lowest objective of a problem over the feasible designs of all runs of the study, of the local searches
    and of the published runs."""
    values = [float(r["lowest_published"]) for r in read("competition_problems.csv")
              if r["problem"] == f"RC{number:02d}" and r["lowest_published"]]
    for path in sorted(RESULTS.glob("runs_*.csv")):
        values += [float(r["f_end"]) for r in read(path.name) if int(r["problem"]) == number and float(r["v_end"]) == 0.0]
    values += [float(r["f_after"]) for r in read("local_search.csv") if int(r["problem"]) == number and float(r["v_after"]) == 0.0]
    return min(values)


def close_last_turbine():
    """Runs with the default settings whose design for RC44 after 100,000 evaluations is feasible, although its
    last turbine stands closer to another one than the 200 m that the constraints ask for."""
    count = 0
    for r in read("runs_released.csv"):
        if int(r["problem"]) == 44 and float(r["v_100000"]) == 0.0:
            places = np.array(r["design_100000"].split(), dtype=float).reshape(-1, 2)
            count += bool(np.hypot(*(places[:-1] - places[-1]).T).min() < 200.0)
    return count


def missing_order():
    """Objective of RC45 at the design in lower_values.csv, with the harmonic orders of the official code and with
    the order 89 in addition, which this code leaves out."""
    r = next(r for r in read("lower_values.csv") if int(r["problem"]) == 45)
    angles = np.radians(np.array(r["design_100000"].split(), dtype=float))

    def distortion(orders):
        amplitude = (np.cos(orders[:, None] * angles) * SIGNS_3_LEVEL).sum(axis=1)
        return math.sqrt((amplitude**2 / orders**4).sum() / (1.0 / orders**4).sum())
    given, complete = distortion(HARMONIC_ORDERS), distortion(np.append(HARMONIC_ORDERS, 89.0))
    if abs(given / float(r["f_100000"]) - 1.0) > 1e-9:
        raise SystemExit("the objective of RC45 is not repeated")
    return given, complete


def library():
    source = "rwcop"
    problems = list(PROBLEMS.values())
    put("problems", len(problems), source)
    put("smallest_dimension", min(p.dimension for p in problems), source)
    put("largest_dimension", max(p.dimension for p in problems), source)
    put("most_constraints", max(p.n_ineq + p.n_eq for p in problems), source)
    put("most_equalities", max(p.n_eq for p in problems), source)
    put("official_tables", len(official_data.TABLES), source)
    put("problems_with_tables", len(official_data.PROBLEMS_WITH_TABLES), source)
    put("problems_without_tables", len(problems) - len(official_data.PROBLEMS_WITH_TABLES), source)
    put("larger_suite_budget", sum(p.max_evaluations > max(P.LEVELS) for p in problems), source)
    if rounded_variables() != ROUNDED:
        raise SystemExit(f"the numbers of rounded variables changed: {rounded_variables()}")
    put("problems_with_rounding", len(ROUNDED), "scripts/make_tables.py")
    put("equality_tolerance", power(rwcop.EQUALITY_TOLERANCE, 1), source)

    lines, category = [], None
    for p in problems:
        if p.category != category:
            category = p.category
            lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{CATEGORIES[category][0]}}}}} \\\\*")
        data = r"\textsuperscript{e}" if p.number in official_data.PROBLEMS_WITH_TABLES else ""
        lines.append(row(marks(p) + data, escape(p.name), p.dimension, ROUNDED.get(p.id, "--"), p.n_ineq, p.n_eq,
                         thousands(p.max_evaluations), value(reference_value(p))))
    write("problems", lines)

    source = "rwcop/tools/output"
    rows = record("verification.csv")
    if not all(r["nonfinite_matched"] == "True" for r in rows):
        raise SystemExit("values that are not finite differ from the official code")
    put("check_points", int(rows[0]["points"]), source)
    fixed = sum(int(r["values"]) for r in rows)
    put("check_values", thousands(fixed), source)
    rows = record("random_check.csv")
    if len(rows) != 57 or any(int(r["outside_tolerance"]) or int(r["pattern_mismatch"]) for r in rows):
        raise SystemExit("the check at random points found a difference")
    put("random_points", thousands(int(rows[0]["points"])), source)
    put("random_designs", thousands(sum(int(r["points"]) for r in rows)), source)
    at_random = sum(int(r["values"]) for r in rows)
    put("random_values_millions", f"{at_random / 1e6:.2f}", source)
    put("compared_values_millions", f"{(fixed + at_random) / 1e6:.2f}", source)
    worst = max(rows, key=lambda r: float(r["max_relative_error"]))
    put("largest_difference", power(float(worst["max_relative_error"])), source)
    put("largest_difference_problem", worst["problem"], source)
    put("problems_tiny_difference", sum(float(r["max_relative_error"]) <= 1e-12 for r in rows), source)
    rows = record("octave_check.csv")
    if len(rows) != 57 or any(int(r["outside_tolerance"]) or int(r["other_kind"]) for r in rows):
        raise SystemExit("the check with GNU Octave found a difference")
    put("octave_program", rows[0]["program"], source)
    put("octave_designs", thousands(sum(int(r["designs"]) for r in rows)), source)
    put("octave_designs_most", thousands(max(int(r["designs"]) for r in rows)), source)
    put("octave_designs_rc44", next(r["designs"] for r in rows if r["problem"] == "RC44"), source)
    put("octave_values_millions", f"{sum(int(r['values']) for r in rows) / 1e6:.2f}", source)
    worst = max(rows, key=lambda r: float(r["largest_relative"]))
    put("octave_largest_difference", power(float(worst["largest_relative"])), source)
    put("octave_largest_difference_problem", worst["problem"], source)
    rows, others = record("study_designs_matlab.csv"), record("study_designs_octave.csv")
    if len(rows) != 57 or len(others) != 57 or any(r["feasible_in_study"] != r["feasible_in_official_code"] for r in rows + others):
        raise SystemExit("the official code does not confirm the best designs")
    put("study_designs", thousands(sum(int(r["designs"]) for r in rows)), source)
    put("study_designs_feasible", thousands(sum(int(r["feasible_in_study"]) for r in rows)), source)
    put("study_designs_difference", power(max(float(r[name]) for r in rows + others for name in (
        "largest_objective_difference", "largest_violation_difference"))), source)

    def reference(name):
        with gzip.open(REFERENCE / name, "rt", encoding="utf-8") as fh:
            return np.genfromtxt(io.StringIO(fh.read()), delimiter=",", names=True)

    single, batch = reference("RC22.csv.gz"), reference("RC22_batch.csv.gz")
    columns = [n for n in single.dtype.names if not n.startswith("x") and n in batch.dtype.names]
    put("rc22_batch_difference", power(max(np.nanmax(np.abs(single[n] - batch[n])) for n in columns), 3), "rwcop/tests/data/reference")
    state = record("persistent_state_check.csv")
    put("rc37_clean", f"{float(state[0]['f']):.3f}", source)
    put("rc37_after_rc34", f"{float(state[1]['f']):.3f}", source)
    put("rc37_equality_difference", f"{float(state[1]['max_abs_h_difference']):.1f}", source)
    for name, form, digits in (("RC18", ".2f", 2), ("RC28", ",.2f", 1), ("RC30", ".5f", 1)):
        p, optimum = PROBLEMS[name], reference_value(PROBLEMS[name])
        put(f"{name.lower()}_listed", format(p.best_known, form), "rwcop")
        put(f"{name.lower()}_optimum", format(optimum, form), "clonalopt/src/clonalopt/references.py")
        excess = 10**digits * 100 * (optimum / p.best_known - 1)
        put(f"{name.lower()}_listed_gap", f"{math.floor(excess) / 10**digits:.{digits}f}", "rwcop")
    put("replaced_references", len(REFERENCE_OVERRIDES), "clonalopt/src/clonalopt/references.py")
    put("rc30_rounding_share", f"{rounding_share():.0f}", "rwcop")
    put("rc24_listed", f"{PROBLEMS['RC24'].best_known:.5f}", "rwcop")
    put("rc24_lowest", f"{math.floor(1e5 * lowest_objective(24)) / 1e5:.5f}", "clonalopt/evaluation/results")
    put("rc44_close_last_turbine", close_last_turbine(), "runs_released.csv")
    ends = [float(r["f_10000"]) if float(r["v_10000"]) == 0.0 else math.inf for r in read("runs_comparison.csv")
            if r["label"] == "slsqp" and int(r["problem"]) == 57]
    put("slsqp_rc57_lowest", f"{min(ends):.2f}", "runs_comparison.csv")
    put("slsqp_rc57_highest", f"{max(ends):.2f}", "runs_comparison.csv")
    for name, objective in zip(("rc45_lowest", "rc45_lowest_with_89"), missing_order()):
        put(name, f"{objective:.4f}", "lower_values.csv")


# --- the released settings ---------------------------------------------------------------------

def settings():
    s, source = Settings(), "clonalopt/src/clonalopt/algorithm.py"
    counts = s.clone_counts()
    put("copies_per_generation", int(counts.sum()), source)
    put("copies_of_the_best", int(counts[0]), source)
    put("evaluations_per_generation", s.evaluations_per_generation(), source)
    put("candidate_settings", len(P.CANDIDATES), "clonalopt/evaluation/protocol.py")
    put("all_configurations", len(P.CONFIGURATIONS), "clonalopt/evaluation/protocol.py")
    put("runs_per_candidate", P.DEVELOPMENT_RUNS, "clonalopt/evaluation/protocol.py")


def totals():
    rows, source = read("totals.csv"), "totals.csv"
    table = {}
    for r in rows:
        group, budget = GROUPS[r["group"], r["name"]], BUDGETS[r["budget"]]
        table[r["method"], group, budget] = r
        prefix = "" if r["method"] == "clonalopt" else r["method"] + "_"
        put(f"{prefix}feasible_{budget}_{group}", r["feasible_in_most_runs"], source)
        put(f"{prefix}near_{budget}_{group}", r["near_best_known"], source)
        if r["method"] == "clonalopt" and budget == "1k":
            put(f"count_{group}", r["problems"], source)
        if group == "all":
            put(f"{prefix}rate_{budget}", f"{100 * float(r['feasible_rate']):.0f}", source)
            if r["method"] == "clonalopt":
                put(f"interval_feasible_{budget}", f"{r['feasible_low']} to {r['feasible_high']}", source)
                put(f"interval_near_{budget}", f"{r['near_low']} to {r['near_high']}", source)

    lines = []

    def add(label, group):
        cells = [table["clonalopt", group, b][column] for column in ("feasible_in_most_runs", "near_best_known")
                 for b in ("1k", "10k", "100k", "suite")]
        lines.append(row(label, table["clonalopt", group, "1k"]["problems"], *cells))

    for name, short in CATEGORIES.values():
        add(name, short)
    lines.append(r"\midrule")
    for a, b in ((2, 5), (6, 10), (11, 30), (31, 158)):
        add(f"{a} to {b} variables", f"d{a}_{b}")
    lines.append(r"\midrule")
    add("No equality constraints", "no_equality")
    add("Equality constraints", "equality")
    lines.append(r"\midrule")
    add("No rounded variables", "continuous")
    add("Rounded variables", "rounded")
    lines.append(r"\midrule")
    add("All problems", "all")
    add("Problems not used for tuning", "other45")
    head = [r" & & \multicolumn{4}{c}{Feasible in most runs} & \multicolumn{4}{c}{Near the best known value} \\",
            r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
            row("Group", "Problems", *(["$10^3$", "$10^4$", "$10^5$", "suite"] * 2))]
    write("totals", tabular("lr*{8}{w{r}{0.75cm}}", head, lines))

    kinds = ("no_equality", "equality", "rounded", "d31_158")
    write("kinds", [row(METHODS[m][0], *(f"{table[m, g, b]['feasible_in_most_runs']}/{table[m, g, b]['near_best_known']}"
                                   for b in ("10k", "100k") for g in kinds)) for m in METHODS])
    return table


def repeated():
    """Ten short runs against one long run, counted by group of problems."""
    rows, source = read("repeated_runs.csv"), "repeated_runs.csv"
    put("repeated_runs", REPEATED, "clonalopt/evaluation/summarize.py")
    cells = {}
    for kind, name, members in groups():
        chosen, group = [r for r in rows if PROBLEMS[r["problem"]].number in members], GROUPS[kind, name]
        counts = {side: sum(r["better"] == word for r in chosen)
                  for side, word in (("short", "short runs"), ("equal", "equal"), ("long", "long run"))}
        shares = {column: f"{100 * statistics.mean(float(r[column]) for r in chosen):.0f}"
                  for column in ("feasible_short_runs", "feasible_long_run", "near_short_runs", "near_long_run")}
        for key, content in {**counts, **shares}.items():
            put(f"repeated_{key}_{group}", content, source)
        cells[group] = (len(chosen), *counts.values(), *shares.values())
    lines = [row(f"{a} to {b} variables", *cells[f"d{a}_{b}"]) for a, b in ((2, 5), (6, 10), (11, 30), (31, 158))]
    lines += [r"\midrule", row("No equality constraints", *cells["no_equality"]), row("Equality constraints", *cells["equality"]),
              r"\midrule", row("All problems", *cells["all"]), r"\midrule"]
    other = read("repeated_populations.csv")
    for antibodies in (Settings().population, *LARGER_POPULATIONS):
        name = "repeated_runs.csv" if antibodies == Settings().population else "repeated_populations.csv"
        chosen = [r for r in (rows if name == source else other) if name == source or int(r["antibodies"]) == antibodies]
        small = [r for r in chosen if int(r["variables"]) <= 30]
        counts = [sum(r["better"] == word for r in small) for word in ("short runs", "equal", "long run")]
        shares = [f"{100 * statistics.mean(float(r[column]) for r in small):.0f}"
                  for column in ("feasible_short_runs", "feasible_long_run", "near_short_runs", "near_long_run")]
        suffix = "" if name == source else f"_{antibodies}_antibodies"
        put(f"count_up_to_30{suffix}", len(small), name)
        for side, n in zip(("short", "equal", "long"), counts):
            put(f"repeated_{side}_up_to_30{suffix}", n, name)
        if suffix:
            middle = [r["better"] for r in chosen if 11 <= int(r["variables"]) <= 30]
            for side, word in (("short", "short runs"), ("long", "long run")):
                put(f"repeated_{side}_d11_30{suffix}", middle.count(word), name)
        lines.append(row(f"Up to 30 variables, {antibodies} antibodies", len(small), *counts, *shares))
    write("repeated", lines)


def per_problem():
    rows, source = read("problems.csv"), "problems.csv"
    by = {}
    for r in rows:
        by.setdefault(r["problem"], {})["suite" if boolean(r["suite_budget"]) else BUDGETS[r["budget"]]] = r
    order = ("1k", "10k", "100k", "suite")
    lines, statistic = [], []
    for name, p in PROBLEMS.items():
        cells = by[name]
        lines.append(row(marks(p), *(cells[b]["feasible_runs"] for b in order),
                         *(optional(cells[b]["median_gap"], power) for b in order)))
        r = cells["suite"]
        statistic.append(row(marks(p), value(float(r["reference"])), *(optional(r[c] if r[v] == "0.0" else "", value) for c, v in
                                         (("best_f", "best_v"), ("median_f", "median_v"))),
                             optional(r["mean_f"], value), optional(r["worst_f"] if r["worst_v"] == "0.0" else "", value),
                             optional(r["std_f"], power), f"{100 * float(r['feasible_rate']):.0f}",
                             power(float(r["mean_v"])), f"{100 * int(r['success_runs']) / int(r['runs']):.0f}",
                             "/".join(r[c] for c in ("violated_over_1", "violated_0.01_to_1", "violated_below_0.01"))))
    write("per_problem", lines)
    write("statistics", statistic)
    for b in order:
        chosen = [cells[b] for cells in by.values()]
        strict = sum(boolean(r["feasible_in_most_runs"]) and r["median_gap"] != ""
                     and float(r["median_f"]) - float(r["reference"]) <= P.GAP_TOLERANCE * abs(float(r["reference"])) for r in chosen)
        put(f"strict_near_{b}", strict, source)
        infeasible = [r["problem"] for r in chosen if not boolean(r["feasible_in_most_runs"])]
        put(f"infeasible_{b}", listing(infeasible), source)
        put(f"infeasible_count_{b}", len(infeasible), source)
        put(f"all_runs_feasible_{b}", sum(r["feasible_runs"] == r["runs"] for r in chosen), source)
        put(f"success_problems_{b}", sum(2 * int(r["success_runs"]) > int(r["runs"]) for r in chosen), source)
    small = [k for k, p in PROBLEMS.items() if abs(reference_value(p)) < 1]
    put("small_reference", len(small), "rwcop")
    put("small_reference_problems", listing(small), "rwcop")
    return by


# Kinds of method, after the titles in the organizers' list of participants
PARTICIPANTS = {
    "SASS": "self-adaptive spherical search",
    "COLSHADE": "differential evolution (L-SHADE)",
    "sCMAgES": "covariance matrix adaptation evolution strategy",
    "BPMAgES": "matrix adaptation evolution strategy with restarts",
    "EnMODE": "multi-operator differential evolution",
    "VMCH": "ensemble of constraint handling techniques",
    "DEQL": "differential evolution with Q-learning",
    "FCHA": "cooperation of biology-inspired and evolutionary algorithms",
    "clonalopt": "clonal selection with repair",
}


def competition():
    """clonalopt among the algorithms of the 2020 competition, at the budgets of the suite."""
    rows, source, lines = read("competition.csv"), "competition.csv", []
    order = sorted(rows, key=lambda r: float(r["measure"]))
    for place, r in enumerate(order, 1):
        name, key = r["algorithm"], r["algorithm"].lower()
        put(f"competition_{key}_feasible", r["feasible_in_most_runs"], source)
        put(f"competition_{key}_near", r["near_best_known"], source)
        put(f"competition_{key}_rate", f"{100 * float(r['feasible_rate']):.0f}", source)
        put(f"competition_{key}_measure", f"{float(r['measure']):.2f}", source)
        put(f"competition_{key}_measure_all_problems", f"{float(r['measure_all_problems']):.3f}", source)
        put(f"competition_{key}_place", place, source)
        put(f"competition_{key}_place_all_problems",
            1 + sum(float(o["measure_all_problems"]) < float(r["measure_all_problems"]) for o in rows), source)
        tests = ("", "", "") if name == "clonalopt" else (
            r["clonalopt_better"], r["no_significant_difference"], r["clonalopt_worse"])
        if name != "clonalopt":
            put(f"competition_{key}_better_equal_worse", "/".join(tests), source)
            put(f"competition_{key}_clonalopt_better", tests[0], source)
            put(f"competition_{key}_clonalopt_worse", tests[2], source)
        lines.append(row(name, PARTICIPANTS[name], r["feasible_in_most_runs"], r["near_best_known"], f"{100 * float(r['feasible_rate']):.0f}",
                         f"{float(r['measure']):.2f}", *(t or "--" for t in tests)))
    write("competition", lines)
    published = [r for r in rows if r["algorithm"] != "clonalopt"]
    put("competition_algorithms", len(published), source)
    put("competition_problems", len(PROBLEMS) - len(LEFT_OUT), "clonalopt/evaluation/competition.py")
    put("competition_runs_per_problem", 25 * len(published), source)
    problems, source = read("competition_problems.csv"), "competition_problems.csv"
    put("competition_never_feasible", listing(r["problem"] for r in problems if not r["lowest_published"]), source)
    below = {r["problem"]: {m: int(r[f"{m}_runs_below"]) for m in PARTICIPANTS if m != "clonalopt" and r[f"{m}_runs_below"] != "0"}
             for r in problems if r["compared"] == "True"}
    put("competition_below", listing(name for name, runs in below.items() if runs), source)
    for name, runs in below.items():
        for m, n in runs.items():
            put(f"competition_{m.lower()}_below_{name.lower()}", n, source)
        if runs:
            lowest = float(next(r["lowest_published"] for r in problems if r["problem"] == name))
            put(f"competition_{name.lower()}_below_by", f"{reference_value(PROBLEMS[name]) - lowest:.1g}", source)
    lowest = float(next(r["lowest_published"] for r in problems if r["problem"] == "RC18"))
    put("competition_rc18_lowest", f"{lowest:.4f}", source)
    put("competition_rc18_feasible", sum(int(v) for r in problems if r["problem"] == "RC18" for k, v in r.items()
                                         if k.endswith("_feasible_runs") and not k.startswith("clonalopt")), source)


def comparison(table):
    rows, source = read("comparison.csv"), "comparison.csv"
    results, by = {}, {}
    for r in rows:
        key = r["method"], BUDGETS[r["budget"]]
        results.setdefault(key, {"clonalopt better": 0, "no significant difference": 0, "method better": 0})[r["result"]] += 1
        by[(*key, r["problem"])] = r
    for (method, budget), c in results.items():
        put(f"{method}_{budget}_better_equal_worse", "/".join(str(c[k]) for k in ("clonalopt better", "no significant difference", "method better")), source)
        put(f"{method}_{budget}_clonalopt_better", c["clonalopt better"], source)
        put(f"{method}_{budget}_equal", c["no significant difference"], source)
        put(f"{method}_{budget}_method_better", c["method better"], source)
    split = {}
    for r in rows:
        group = "equality" if int(r["equality"]) and PROBLEMS[r["problem"]].number not in ZERO_CONSTRAINTS else "no_equality"
        key = r["method"], group, BUDGETS[r["budget"]]
        split.setdefault(key, {"clonalopt better": 0, "no significant difference": 0, "method better": 0})[r["result"]] += 1
    for (method, group, budget), c in split.items():
        for result, word in (("clonalopt better", "clonalopt_better"), ("no significant difference", "equal"), ("method better", "method_better")):
            put(f"{method}_{budget}_{word}_{group}", c[result], source)
        if sum(c.values()) != int(table["clonalopt", group, budget]["problems"]):
            raise ValueError("comparison.csv and totals.csv divide the problems in different ways")
    write("split", [row(METHODS[m][0], *("/".join(str(n) for n in split[m, group, b].values())
                                         for group in ("no_equality", "equality") for b in ("1k", "10k", "100k")))
                    for m in METHODS if m != "clonalopt"])
    ranks = {(r["method"], BUDGETS[r["budget"]]): float(r["mean_rank"]) for r in read("ranks.csv")}
    for (method, budget), rank in ranks.items():
        put(f"{method}_rank_{budget}", f"{rank:.0f}", "ranks.csv")
    lines = {method: [] for method in METHODS}
    for r in read("ranks.csv"):
        put(f"{r['method']}_measure_{BUDGETS[r['budget']]}", f"{float(r['competition_measure']):.2f}", "ranks.csv")
        lines[r["method"]].append((float(r["mean_rank"]), float(r["competition_measure"])))
    write("ranks", [row(METHODS[m][0], *(f"{a:.0f}" for a, _ in cells), *(f"{b:.2f}" for _, b in cells)) for m, cells in lines.items()])
    competition()
    seconds = {}
    for r in read("timing.csv") if (RESULTS / "timing.csv").exists() else []:
        seconds.setdefault(r["method"], []).append(float(r["median_seconds"]))
    lines, budgets = [], ("1k", "10k", "100k")
    counts = {(m, c, b): int(table[m, "all", b][c]) for m in METHODS for b in budgets
              for c in ("feasible_in_most_runs", "near_best_known")}
    for method, (label, _) in METHODS.items():
        cells = []
        for c in ("feasible_in_most_runs", "near_best_known"):
            for b in budgets:
                n = counts[method, c, b]
                cells.append(f"\\textbf{{{n}}}" if n == max(counts[m, c, b] for m in METHODS) else n)
        cells += ["" if method == "clonalopt" else numbers[f"{method}_{b}_better_equal_worse"][0] for b in budgets]
        cells.append(f"{statistics.median(seconds[method]):.2f}" if method in seconds else "")
        lines.append(row(label.split(" (")[0].split(", repeated")[0].split(" with repair")[0], *cells))
    head = [r" & \multicolumn{3}{c}{Feasible in} & \multicolumn{3}{c}{Near best} & \multicolumn{3}{c}{clonalopt better/no} & Time \\",
            r" & \multicolumn{3}{c}{most runs} & \multicolumn{3}{c}{known value} & \multicolumn{3}{c}{difference/worse} & (s) \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
            row("Method", *(["$10^3$", "$10^4$", "$10^5$"] * 3), "$10^4$")]
    write("optimizers", tabular("lrrrrrrcccr", head, lines))

    others = [m for m in METHODS if m != "clonalopt"]
    feasible, gaps = [], {b: [] for b in ("10k", "100k")}
    smallest_gaps = {(m, b): 0 for m in METHODS for b in gaps}
    runs = {(r["method"], BUDGETS[r["budget"]], r["problem"]): r for r in rows}
    reference = {name: reference_value(p) for name, p in PROBLEMS.items()}
    for name, p in PROBLEMS.items():
        cells = []
        for b in ("10k", "100k"):
            cells.append(runs[others[0], b, name]["clonalopt_feasible_runs"])
            cells += [runs[m, b, name]["method_feasible_runs"] for m in others]
        feasible.append(row(marks(p), *cells))
        for b in gaps:
            values = []
            for m in METHODS:
                r, side = (runs[others[0], b, name], "clonalopt") if m == "clonalopt" else (runs[m, b, name], "method")
                f, v = float(r[f"{side}_median_f"]), float(r[f"{side}_median_v"])
                values.append((f - reference[name]) / max(1.0, abs(reference[name])) if v == 0.0 else None)
                near = values[-1] is not None and values[-1] <= 0.01
                if near != (r[f"{side}_near_best_known"] == "True"):
                    raise SystemExit(f"comparison.csv: the gap of {m} on {name} after {b} evaluations contradicts its result")
            shown = ["none" if g is None else "$<10^{-8}$" if abs(g) < 1e-8 else power(g) for g in values]
            smallest = min(((g, text) for g, text in zip(values, shown) if g is not None), default=(None, None))[1]
            cells = []
            for m, text in zip(METHODS, shown):
                if text == smallest:
                    smallest_gaps[m, b] += 1
                    text = r"$\mathbf{" + text.strip("$") + "}$"
                if m != "clonalopt":
                    text += {"clonalopt better": r"\,$-$", "method better": r"\,$+$"}.get(runs[m, b, name]["result"], r"\,\phantom{$+$}")
                cells.append(text)
            gaps[b].append(row(marks(p), *cells))
    write("comparison_feasible", feasible)
    for b in gaps:
        write(f"comparison_gap_{b}", gaps[b])
        for m in METHODS:
            own = [runs[others[0], b, name]["clonalopt_feasible_runs"] if m == "clonalopt" else
                   runs[m, b, name]["method_feasible_runs"] for name in PROBLEMS]
            prefix = "" if m == "clonalopt" else m + "_"
            put(f"{prefix}never_feasible_{b}", sum(int(n) == 0 for n in own), source)
            if m != "clonalopt":
                medians = {name: runs[m, b, name] for name in PROBLEMS if float(runs[m, b, name]["method_median_v"]) == 0.0}
                put(f"{m}_strict_near_{b}", sum(float(r["method_median_f"]) - reference[name] <= 0.01 * abs(reference[name])
                                                for name, r in medians.items()), source)
            put(f"{prefix}smallest_gap_{b}", smallest_gaps[m, b], source)
    return by


def other_rules():
    """Tests whose result depends on the rules of the evaluation."""
    rows, source = read("robustness.csv"), "robustness.csv"
    single, overall = [r for r in rows if r["problem"] != "all"], [r for r in rows if r["problem"] == "all"]
    for key, tests in (("single", single), ("overall", overall)):
        put(f"other_rules_{key}", thousands(len(tests)), source)
        put(f"other_rules_{key}_changed", sum(r["result"] != r["result_other"] for r in tests), source)
    counts = {}
    for r in single:
        if r["table"] == "comparison":
            for rules in ("result", "result_other"):
                balance = {"clonalopt better": 1, "method better": -1}.get(r[rules], 0)
                key = r["test"], r["budget"], rules
                counts[key] = counts.get(key, 0) + balance
    turned = [(m, b) for m, b, rules in counts if rules == "result"
              and (counts[m, b, "result"] > 0) - (counts[m, b, "result"] < 0) != (counts[m, b, "result_other"] > 0) - (counts[m, b, "result_other"] < 0)]
    put("other_rules_turned", len(turned) or "no", source)
    optimizers = [r for r in overall if r["test"].startswith("optimizers: ")]
    changed = [r for r in optimizers if r["result"] != r["result_other"]]
    put("other_rules_optimizers", len(optimizers), source)
    put("other_rules_optimizers_changed", len(changed), source)
    for r in changed:
        put(f"{r['test'].split(': ')[1]}_other_rules_p_{BUDGETS[r['budget']]}", p_value(float(r["p_holm_other"])), source)


def lower_values(by, others):
    """Feasible designs below the listed best known values, and the number of problems near the best known
    value when these lower values are the references."""
    rows, source = read("lower_values.csv"), "lower_values.csv"
    checked = [record(f"lower_values_{program}.csv") for program in ("matlab", "octave")]
    lowest, lines = {}, []
    for r in rows:
        p = rwcop.get_problem(int(r["problem"]))
        lowest[p.id] = float(r["f_100000"])
        counts = [c.split() for c in r["runs"].split(", ")]
        lines.append(row(marks(p), value(float(r["listed"])), value(lowest[p.id]), SHORT[r["method"]],
                         ", ".join(f"{SHORT[m]} {n}" for m, n in counts)))
    if any({r["problem"] for r in rows} != set(lowest) or any(r["feasible_in_official_code"] != "1" for r in rows) for rows in checked):
        raise ValueError("the records in rwcop/tools/output do not confirm the designs of lower_values.csv")
    write("lower_values", lines)
    put("lower_count", len(rows), source)
    put("lower_problems", listing(lowest), source)
    put("lower_difference", power(max(float(r["largest_objective_difference"]) for rows in checked for r in rows)), "rwcop/tools/output")

    def near(name, f, v):
        reference = lowest.get(name, reference_value(PROBLEMS[name]))
        return float(v) == 0.0 and float(f) - reference <= P.GAP_TOLERANCE * max(1.0, abs(reference))

    medians = {("clonalopt", b): {name: (cells[b]["median_f"], cells[b]["median_v"]) for name, cells in by.items()}
               for b in BUDGETS.values()}
    for (method, b, name), r in others.items():
        medians.setdefault((method, b), {})[name] = r["method_median_f"], r["method_median_v"]
    for (method, b), entries in medians.items():
        prefix = "" if method == "clonalopt" else method + "_"
        count = sum(near(name, *entry) for name, entry in entries.items())
        lost = [name for name, (f, v) in entries.items() if name in lowest and not near(name, f, v) and float(v) == 0.0
                and float(f) - reference_value(PROBLEMS[name]) <= P.GAP_TOLERANCE * max(1.0, abs(reference_value(PROBLEMS[name])))]
        if count + len(lost) != int(numbers[f"{prefix}near_{b}_all"][0]):
            raise ValueError(f"the counts of {method} do not agree")
        put(f"{prefix}near_lower_{b}", count, source)
        put(f"{prefix}near_lost_{b}", listing(lost) or "none", source)


def control():
    rows, source = read("control.csv"), "control.csv"
    by = {}
    for r in rows:
        by.setdefault(r["problem"], {})[BUDGETS[r["budget"]]] = r
    lines = []
    for name, p in PROBLEMS.items():
        cells = []
        for b in ("1k", "10k", "100k"):
            r = by[name][b]
            mark = {"control better": r"\,$+$", "control worse": r"\,$-$"}.get(r["result"], "")
            cells += [r["wins"], r["ties"], r["losses"] + mark]
        lines.append(row(marks(p), *cells))
    write("control", lines)
    for b in ("1k", "10k", "100k"):
        for group, members in (("dev12", P.DEVELOPMENT_PROBLEMS), ("other45", P.OTHER_PROBLEMS)):
            chosen = [by[f"RC{k:02d}"][b] for k in members]
            pairs = sum(int(r[c]) for r in chosen for c in ("wins", "ties", "losses"))
            for c in ("wins", "ties", "losses"):
                n = sum(int(r[c]) for r in chosen)
                put(f"control_{c}_{b}_{group}", thousands(n), source)
                put(f"control_{c}_{b}_{group}_percent", f"{100 * n / pairs:.0f}", source)
            put(f"control_pairs_{b}_{group}", thousands(pairs), source)
            for result, word in (("control better", "better"), ("control worse", "worse"), ("no significant difference", "equal")):
                put(f"control_{word}_{b}_{group}", sum(r["result"] == result for r in chosen), source)
    units, signs, tests = {}, {"within": [], "between": []}, read("overall.csv")
    for name, column in (("overall_significant", "p_holm"), ("overall_significant_separate", "p_holm_separate")):
        put(name, sum(float(r[column]) <= 0.05 for r in tests), "overall.csv")
    for r in tests:
        if r["family"].startswith("step-size control"):
            group = "other45" if "45" in r["family"] else "dev12"
            put(f"control_p_{BUDGETS[r['budget']]}_{group}", p_value(float(r["p_holm"])), "overall.csv")
            units[group] = r["units"]
        elif r["family"] == "optimizers":
            put(f"{r['comparison']}_rank_p_{BUDGETS[r['budget']]}", p_value(float(r["p_holm"])), "overall.csv")
            put(f"{r['comparison']}_rank_p_separate_{BUDGETS[r['budget']]}", p_value(float(r["p_holm_separate"])), "overall.csv")
            units["all"] = r["units"]
            for pairs, shares in signs.items():
                shares.append(float(r[f"same_sign_{pairs}"]))
    for group, n in units.items():
        put(f"units_{group}", n, "overall.csv")
    for pairs, shares in signs.items():
        put(f"same_sign_{pairs}", f"{100 * sum(shares) / len(shares):.0f}", "overall.csv")


LABELS = {
    "population": ("Population $N$", ("10", "50", "100")), "clone_factor": (r"Copies $\beta$", ("0.7", "2.8")),
    "cloning": ("Copies by rank", ("equal",)), "decay": (r"Decay $\rho$", ("0", "2.5", "5")),
    "newcomer_share": ("Newcomers $d/N$", ("0", "0.2")), "adaptive": ("Step control", ("off",)),
    "target_success": ("Target share $P^{*}$", ("0.1", "0.3")), "step_factor": ("Step factor $c$", ("1.1", "1.6")),
    "repair_steps": ("Repair steps $K$", ("0", "3", "10")),
    "clonal-elements": ("Copies by rank, decay and newcomers", ("off",)),
}


def variants(table):
    source = "variants.csv"
    rows = {(r["variant"], r["runs_file"], BUDGETS[r["budget"]]): r for r in read("variants.csv")}
    p = {(r["family"], r["comparison"], BUDGETS[r["budget"]]): float(r["p_holm"]) for r in read("overall.csv")}
    classes = ("2 to 5 variables", "6 to 10 variables", "11 to 30 variables", "31 to 158 variables", "power systems")

    def line(label, setting, variant, file, budget):
        r = rows[variant, f"runs_{file}.csv", budget]
        q = p[f"changed settings ({file})", variant, budget]
        star = r"\,*" if q <= 0.05 else ""
        key = (f"{variant}_{file}" if file != "settings" else variant).replace(" ", "_")
        put(f"{key}_{budget}_feasible", r["feasible_in_most_runs"], source)
        put(f"{key}_{budget}_near", r["near_best_known"], source)
        put(f"{key}_{budget}_score", f"{100 * float(r['score']):.0f}", source)
        put(f"{key}_{budget}_p", p_value(q), "overall.csv")
        for c in classes:
            put(f"{key}_{budget}_score_{c.split(' var')[0].replace(' to ', '_').replace(' ', '_')}", f"{100 * float(r[f'score, {c}']):.0f}", source)
            put(f"{key}_{budget}_feasible_{c.split(' var')[0].replace(' to ', '_').replace(' ', '_')}", r[f"feasible, {c}"], source)
        return r, row(label, setting, r["feasible_in_most_runs"], r["near_best_known"], f"{100 * float(r['score']):.0f}{star}",
                      *(f"{100 * float(r[f'score, {c}']):.0f}" for c in classes[:4]), r[f"feasible, {classes[4]}"])

    base = table["clonalopt", "all", "10k"], table["clonalopt", "power", "10k"]
    for budget in ("1k", "10k"):
        a, b = table["clonalopt", "all", budget], table["clonalopt", "power", budget]
        lines = [row("Default settings", "", a["feasible_in_most_runs"], a["near_best_known"], *(["50"] * 5), b["feasible_in_most_runs"]), r"\midrule"]
        for name, (label, changes) in LABELS.items():
            for change in changes:
                lines.append(line(label, change, f"{name}-{change}", "settings", budget)[1])
        head = [r" & & \multicolumn{2}{c}{Number of problems} & \multicolumn{5}{c}{Share of paired runs won (\%)} & Power \\",
                r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}",
                row("Element", "Setting", "feasible", "near", "all", "2--5", "6--10", "11--30", "31--158", "systems")]
        write(f"settings_{budget}", tabular("ll*{2}{w{r}{1.12cm}}*{4}{w{r}{0.72cm}}w{r}{1cm}r", head, lines))
    lines = []
    for budget in ("1k", "10k", "100k"):
        for label, setting, variant, file in (("Population $N$", "50", "population-50", "populations"),
                                              ("Population $N$", "100", "population-100", "populations"),
                                              ("Evolution strategy", "same operators", "evolution strategy", "elements")):
            lines.append(line(f"${10 ** (3 + ('1k', '10k', '100k').index(budget)):,}$".replace(",", "{,}") + " & " + label, setting, variant, file, budget)[1])
    head = [r" & & & \multicolumn{2}{c}{Number of problems} & \multicolumn{5}{c}{Share of paired runs won (\%)} & Power \\",
            r"\cmidrule(lr){4-5}\cmidrule(lr){6-10}",
            row("Evaluations", "Change", "Setting", "feasible", "near", "all", "2--5", "6--10", "11--30", "31--158", "systems")]
    write("settings_100k", tabular("rll*{2}{w{r}{1.12cm}}*{4}{w{r}{0.72cm}}w{r}{1cm}r", head, lines))

    # The elements of the method for the main text, grouped by their origin.
    s = Settings()
    elements = [
        (r"From clonal selection \cite{decastro2002}", [("Copies by rank", f"$\\beta={s.clone_factor:g}$", "cloning-equal"),
                                   ("Smaller steps for better designs", f"$\\rho={s.decay:g}$", "decay-0"),
                                   ("Random newcomers", f"$d/N={s.newcomer_share:g}$", "newcomer_share-0"),
                                   ("These three elements", "", "clonal-elements-off")]),
        (r"From evolution strategies \cite{hansen2015,wang2017}", [("Step-size control", f"$P^{{*}}={s.target_success:g}$, $c={s.step_factor:g}$", "adaptive-off")]),
        (r"From gradient-based repair \cite{chootinan2006,molinaperez2024}", [("Repair", f"$K={s.repair_steps}$", "repair_steps-0")]),
    ]
    lines = [row("None", "", base[0]["feasible_in_most_runs"], base[0]["near_best_known"], "50")]
    for origin, members in elements:
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{origin}}}}} \\\\")
        for label, default, variant in members:
            r = rows[variant, "runs_settings.csv", "10k"]
            q = p["changed settings (settings)", variant, "10k"]
            lines.append(row(label, default, r["feasible_in_most_runs"], r["near_best_known"],
                             f"{100 * float(r['score']):.0f}" + (r"\,*" if q <= 0.05 else "")))
    head = [r" & & \multicolumn{2}{c}{Number of problems} & Paired runs \\", r"\cmidrule(lr){3-4}",
            row("Element left out", "Default", "feasible", "near best", r"won (\%)")]
    write("elements", tabular("ll*{2}{w{r}{1.35cm}}r", head, lines))
    more = int(numbers["evolution_strategy_elements_10k_feasible"][0]) - int(base[0]["feasible_in_most_runs"])
    put("evolution_strategy_elements_10k_more", more, source)


def configuration(label):
    """Label of a configuration in the notation of the paper."""
    c = P.CONFIGURATIONS[label]
    return (f"{c['cloning']} copies, $N={c['population']}$, $\\beta={c['clone_factor']:g}$, $\\rho={c['decay']:g}$, "
            f"$K={c['repair_steps']}$")


OPTIONS = {
    "es": lambda o: f"$\\mu={o['population']}$, $\\lambda/\\mu={o['offspring']}$, $K={o['repair_steps']}$",
    "de": lambda o: f"\\texttt{{{o['strategy']}}}, population factor {o['popsize']}, crossover probability "
                    f"{o['recombination']:g}, tolerance {value(o['tolerance'], 1)}, rules applied to "
                    + ("the mean violation" if o.get("handling") == "mean" else "every constraint"),
    "isres": lambda o: f"{o['offspring']} offspring, ranking probability {o['ranking_probability']:g}",
    "cmaes": lambda o: {"lagrangian": "augmented Lagrangian", "penalty": "penalty function"}[o["handling"]]
                       + f", initial step size {o['step']:g}, population factor {o['population']:g}",
    "slsqp": lambda o: {"none": "no scaling", "objective": "objective scaled to a largest derivative of {:g}",
                        "all": "all functions scaled to a largest derivative of {:g}"}[o.get("scaling", "none")].format(o.get("gradient"))
                       + f", tolerance {value(o.get('tolerance', 1e-6), 1)}",
}
"""Options of the other optimizers in the words of the paper."""


def selection():
    rows, source = read("selection.csv"), "selection.csv"
    lines = []
    names, ratios = {"clonalopt": "clonalopt", **{m: METHODS[m][0] for m in METHODS}}, []
    for method in ("clonalopt", *OPTIONS):
        chosen = next(r for r in rows if r["method"] == method and boolean(r["chosen"]))
        mine = sorted((r for r in rows if r["method"] == method), key=lambda r: float(r["score_10000"]))
        put(f"{method}_candidates", len(mine), source)
        default, shown = None, "default settings"
        if method != "clonalopt":
            labels = {P.options_label(method, o): o for o in P.COMPARED_OPTIONS[method]}
            shown = OPTIONS[method](labels[chosen["candidate"]])
            if method != "es":          # the evolution strategy belongs to no library
                default = next(r for r in mine if r["candidate"] == next(iter(labels)))
        lines.append(row(names[method], len(mine), shown, f"{float(chosen['score_10000']):.1f}",
                         f"{float(mine[1]['score_10000']):.1f}", "" if default is None else f"{float(default['score_10000']):.1f}",
                         chosen["development_problems_feasible_in_most_runs"]))
        put(f"{method}_chosen", shown, source)
        if default is not None:
            ratios.append(float(default["score_10000"]) / float(chosen["score_10000"]))
    put("smallest_default_ratio", f"{min(ratios):.1f}", source)
    put("largest_default_ratio", f"{max(ratios):.1f}", source)
    write("selection", lines)
    tuning = [r for r in read("runs_configurations.csv") if int(r["problem"]) in P.DEVELOPMENT_PROBLEMS]
    put("tuning_runs", thousands(len(tuning)), "runs_configurations.csv")
    put("tuning_evaluations", f"{sum(int(r['used']) for r in tuning) / 1e6:.0f}", "runs_configurations.csv")
    for method in OPTIONS:
        used = sum(int(r["used"]) for r in read("runs_candidates.csv") if r["label"].split(" ")[0] == method)
        put(f"{method}_tuning_evaluations", f"{used / 1e6:.0f}", "runs_candidates.csv")
    ours = [r for r in rows if r["method"] == "clonalopt"]
    chosen = next(r for r in ours if boolean(r["chosen"]))
    put("selection_confirms_release", chosen["candidate"] == P.RELEASED, source)
    put("released_score", f"{float(next(r for r in ours if r['candidate'] == P.RELEASED)['score_10000']):.1f}", source)
    ours = sorted((r for r in ours if r["candidate"] != P.RELEASED), key=lambda r: float(r["score_10000"]))
    put("next_candidates", listing([re.search(r"repair([0-9]+)", r["candidate"]).group(1) for r in ours[:2]]), source)
    put("next_scores", listing([f"{float(r['score_10000']):.1f}" for r in ours[:2]]), source)
    without = min(float(r["score_10000"]) for r in ours if r["candidate"].endswith("repair0"))
    put("best_score_without_repair", f"{without:.1f}", source)

    rows = read("draws.csv")
    put("draws", thousands(sum(int(r["draws"]) for r in rows)), "draws.csv")
    released = next((r for r in rows if boolean(r["released"])), None)
    put("draws_choosing_release", f"{100 * float(released['share_of_draws']):.0f}" if released else "0", "draws.csv")
    for r in rows:
        steps = re.search(r"repair([0-9]+)$", r["chosen"]).group(1)
        if r["chosen"].rsplit("-", 1)[0] == P.RELEASED.rsplit("-", 1)[0]:
            put(f"draws_repair_{steps}", f"{100 * float(r['share_of_draws']):.1f}", "draws.csv")
            put(f"draws_repair_{steps}_feasible", f"{float(r['mean_feasible_of_other_45']):.1f}", "draws.csv")
            put(f"draws_repair_{steps}_feasible_released", f"{float(r['mean_feasible_of_other_45_released']):.1f}", "draws.csv")
    same = sum(int(r["draws"]) for r in rows if r["chosen"].rsplit("-", 1)[0] == P.RELEASED.rsplit("-", 1)[0])
    put("draws_with_other_settings", thousands(sum(int(r["draws"]) for r in rows) - same), "draws.csv")
    lines = [row(configuration(r["chosen"]) + (" (released)" if boolean(r["released"]) else ""), f"{100 * float(r['share_of_draws']):.1f}", f"{float(r['score_on_all_problems']):.1f}",
                 f"{float(r['mean_feasible_of_other_45']):.1f}", f"{float(r['mean_feasible_of_other_45_released']):.1f}") for r in rows]
    write("draws", lines)


# --- failures, environments, run time ----------------------------------------------------------

def failures(by):
    effort = {(r["problem"], "suite" if boolean(r["suite_budget"]) else BUDGETS[r["budget"]]): r for r in read("effort.csv")}
    local = {(r["search"], r["problem"]): r for r in read("local_search_summary.csv")}
    lines = []
    for name, p in PROBLEMS.items():
        r = by[name]["100k"]
        gap = float(r["median_gap"]) if r["median_gap"] else None
        if boolean(r["feasible_in_most_runs"]) and (gap is None or gap <= 0.1):
            continue
        s, repaired = local["slsqp", name], local.get(("repair-limits", name))
        lines.append(row(marks(p), p.dimension, ROUNDED.get(name, "--"), p.n_eq, r["feasible_runs"], by[name]["suite"]["feasible_runs"],
                         "--" if gap is None else power(gap), power(float(effort[name, "suite"]["median_scale"])),
                         optional(s["median_v_of_infeasible_before"], power), int(s["runs"]) - int(s["infeasible_after"]),
                         int(s["runs"]) - int(repaired["infeasible_after"]) if repaired else "--",
                         s["near_before"], s["near_after"], local["slsqp-scaled", name]["near_after"]))
    write("failures", lines)
    searches_from_the_best_designs(local)
    later = [name for name in PROBLEMS if boolean(by[name]["100k"]["feasible_in_most_runs"]) and not boolean(by[name]["10k"]["feasible_in_most_runs"])]
    put("feasible_later", len(later), "problems.csv")
    put("feasible_later_problems", listing(later), "problems.csv")
    slow = ("RC06", "RC07", "RC40", "RC42", "RC43")
    put("new_runs_smallest_chance", percent_chance(min(new_runs(PROBLEMS[n], by[n]) for n in slow)), "problems.csv")
    longer = [int(by[n]["suite"]["feasible_runs"]) for n in slow]
    put("longer_runs_feasible", f"{min(longer)} to {max(longer)}", "problems.csv")
    power_rows = []
    for name, p in PROBLEMS.items():
        if p.category != "power system":
            continue
        cells = by[name]
        power_rows.append(row(marks(p), p.dimension, p.n_ineq, p.n_eq, *(cells[b]["feasible_runs"] for b in ("1k", "10k", "100k", "suite")),
                              percent_chance(new_runs(p, cells)),
                              *("0" if float(cells[b]["median_v"]) == 0 else power(float(cells[b]["median_v"])) for b in ("10k", "100k", "suite")),
                              thousands(p.max_evaluations)))
    write("power_systems", power_rows)
    lines = []
    for low, high in ((2, 5), (6, 10), (11, 30), (31, 64), (74, 158)):
        members = [name for name, p in PROBLEMS.items() if low <= p.dimension <= high and p.n_ineq + p.n_eq > 0]
        for b in ("1k", "10k", "suite"):
            chosen = [effort[name, b] for name in members]
            lines.append(row(f"{low}--{high}", len(members), {"1k": "$10^3$", "10k": "$10^4$", "suite": "suite"}[b],
                             *(f"{100 * statistics.mean(float(r[f'{c}_share']) for r in chosen):.0f}" for c in ("clones", "gradients", "repair", "newcomers", "initial")),
                             f"{statistics.median(float(r['median_generations']) for r in chosen):.0f}"))
    write("effort", lines)
    largest = [name for name, p in PROBLEMS.items() if p.dimension == max(q.dimension for q in PROBLEMS.values())][0]
    for b in ("1k", "10k", "suite"):
        r = effort[largest, b]
        put(f"largest_gradients_{b}", f"{100 * float(r['gradients_share']):.0f}", "effort.csv")
        put(f"largest_repair_{b}", f"{100 * float(r['repair_share']):.0f}", "effort.csv")
        shares = [float(effort[name, b]["gradients_share"]) + float(effort[name, b]["repair_share"]) for name in PROBLEMS]
        put(f"median_gradients_and_repair_{b}", f"{100 * statistics.median(shares):.0f}", "effort.csv")
    put("largest_problem", largest, "rwcop")


def new_runs(p, cells):
    """Chance that one of several runs of 100,000 evaluations is feasible, when as many are made as the
    budget of the suite allows, drawn without replacement from the runs of the study."""
    runs, feasible = int(cells["100k"]["runs"]), int(cells["100k"]["feasible_runs"])
    several = p.max_evaluations // 100_000
    return 1.0 - math.comb(runs - feasible, several) / math.comb(runs, several)


def percent_chance(share):
    """Percent, rounded down to one decimal below 100, so that 100 means certain."""
    return "100" if share == 1.0 else f"{math.floor(1000.0 * share) / 10.0:.1f}"


def is_near(number, f, v):
    """Whether a result, written as in the run records, is feasible and near the best known value."""
    reference = reference_value(PROBLEMS[f"RC{number:02d}"])
    return float(v) == 0.0 and float(f) - reference <= 0.01 * max(1.0, abs(reference))


def searches_from_the_best_designs(local):
    source = "local_search_summary.csv"

    def majority(search, column):
        """Problems with more than half of the runs near the best known value or infeasible."""
        return [n for n in PROBLEMS if 2 * int(local[search, n][column]) > int(local[search, n]["runs"])]

    before, after, scaled = majority("slsqp", "near_before"), majority("slsqp", "near_after"), majority("slsqp-scaled", "near_after")
    put("searched_near", len(after), source)
    put("searched_gained", len(set(after) - set(before)), source)
    put("searched_gained_problems", listing([n for n in after if n not in before]), source)
    put("searched_near_scaled", len(scaled), source)
    success_by_step([n for n in after if n not in before])
    put("searched_gained_only_scaled", listing([n for n in scaled if n not in after]) or "none", source)
    put("searched_infeasible", len(majority("slsqp", "infeasible_after")), source)
    for name in ("RC03", "RC05", "RC06", "RC16", "RC24", "RC25"):
        put(f"searched_near_{name.lower()}", local["slsqp", name]["near_after"], source)
        put(f"searched_near_scaled_{name.lower()}", local["slsqp-scaled", name]["near_after"], source)
    gained = [n for n in after if n not in before]
    far = [float(r["distance"]) for r in read("local_search.csv") if r["search"] == "slsqp" and f"RC{int(r['problem']):02d}" in gained
           and is_near(int(r["problem"]), r["f_after"], r["v_after"]) and not is_near(int(r["problem"]), r["f_before"], r["v_before"])]
    put("searched_gained_runs", len(far), "local_search.csv")
    put("searched_gained_distance", f"{100 * statistics.median(far):.0f}", "local_search.csv")
    from_random = {r["problem"]: r for r in read("comparison.csv") if r["method"] == "slsqp" and BUDGETS[r["budget"]] == "100k"}
    put("searched_gained_from_random", sum(boolean(from_random[n]["method_near_best_known"]) for n in gained), "comparison.csv")
    for name in ("RC03", "RC16", "RC18", "RC25"):
        put(f"gradient_ratio_{name.lower()}", power(float(local["slsqp", name]["median_gradient_ratio"])), source)
    put("jumps_rc24", local["slsqp", "RC24"]["runs_with_jumps"], source)
    put("jumps_problems", listing([n for n in PROBLEMS if int(local["slsqp", n]["runs_with_jumps"])]), source)
    put("dependent_rc01", local["slsqp", "RC01"]["runs_with_dependent_equalities"], source)
    ends = sorted(float(r["f_after"]) for r in read("local_search.csv")
                  if r["search"] == "slsqp-scaled" and r["problem"] == "3" and float(r["v_after"]) == 0.0)
    groups = [[ends[0]]]
    for f in ends[1:]:
        if f - groups[-1][-1] <= 1e-4 * max(1.0, abs(f)):
            groups[-1].append(f)
        else:
            groups.append([f])
    frequent = sorted(sorted(groups, key=len, reverse=True)[:2])
    put("searched_rc03_optima", " or ".join(f"${g[0]:.2f}$" for g in frequent), "local_search.csv")
    put("searched_rc03_optima_runs", sum(len(g) for g in frequent), "local_search.csv")
    searches = {k: [(float(r["f_before"]), float(r["f_after"])) for r in read("local_search.csv")
                    if r["search"] == "slsqp" and r["problem"] == str(k) and float(r["v_after"]) == 0.0] for k in (5, 44)}
    put("searched_rc05_second", sum(abs(after + 100.0) < 0.01 for _, after in searches[5]), "local_search.csv")
    put("searched_rc05_third", sum(-3.0 < after < 0.01 for _, after in searches[5]), "local_search.csv")
    put("searched_rc44_lowest", f"${min(before for before, _ in searches[44]):,.0f}$".replace(",", "{,}"), "local_search.csv")
    put("searched_rc44_highest", f"${max(before for before, _ in searches[44]):,.0f}$".replace(",", "{,}"), "local_search.csv")
    put("searched_rc44_gain", power(statistics.median((before - after) / abs(before) for before, after in searches[44]), 1), "local_search.csv")
    repair_steps(local, [n for n in PROBLEMS if 2 * int(local["slsqp", n]["infeasible_before"]) > int(local["slsqp", n]["runs"])])


REPAIRS = {"own": "repair", "scaled": "repair-scaled", "keep": "repair-keep", "bounds": "repair-bounds", "limits": "repair-limits"}


def repair_steps(local, unsolved):
    """Infeasible runs from which each repair step led to a feasible design."""
    source = "local_search_summary.csv"
    repairs = {n: {"starts": int(local["repair", n]["runs"]),
                   **{name: int(local[search, n]["runs"]) - int(local[search, n]["infeasible_after"]) for name, search in REPAIRS.items()}}
               for n in PROBLEMS if ("repair", n) in local}
    write("repairs", [row(marks(PROBLEMS[n]), PROBLEMS[n].dimension, PROBLEMS[n].n_eq, *r.values()) for n, r in repairs.items()])
    put("repair_starts", sum(r["starts"] for r in repairs.values()), source)
    solved = [n for n, r in repairs.items() if 2 * r["limits"] > r["starts"]]
    partly = [n for n, r in repairs.items() if 0 < r["limits"] and n not in solved]
    for label, members in (("solved", solved), ("partly", partly)):
        put(f"repair_{label}_problems", listing(members), source)
        put(f"repair_{label}_unsolved", listing([n for n in members if n in unsolved]), source)
        for name in ("starts", *REPAIRS):
            put(f"repair_{label}_{name}", sum(repairs[n][name] for n in members), source)
    for name, other in (("keep", "bounds"), ("bounds", "keep")):
        members = [n for n in solved if 2 * repairs[n][name] > repairs[n]["starts"] >= 2 * repairs[n][other]]
        put(f"repair_solved_by_{name}", listing(members), source)
        put(f"repair_unsolved_by_{name}", listing([n for n in members if n in unsolved]), source)
    put("repair_never_problems", listing([n for n, r in repairs.items() if not any(r[name] for name in REPAIRS)]), source)


def scaled_constraints():
    """Runs of clonalopt with scaled constraints against the runs of the default settings."""
    source = "scaled_constraints_summary.csv"
    rows = {r["problem"]: r for r in read(source)}
    total = rows.pop("all")
    put("scaled_constraints_problems", len(rows), source)
    put("scaled_constraints_won", f"{100 * (int(total['wins']) + 0.5 * int(total['ties'])) / int(total['runs']):.0f}", source)
    put("scaled_constraints_p", p_value(float(total["p"])), source)
    significant = [n for n, r in rows.items() if float(r["p_holm"]) <= 0.05]
    put("scaled_constraints_better", listing([n for n in significant if int(rows[n]["wins"]) > int(rows[n]["losses"])]) or "none", source)
    put("scaled_constraints_worse", listing([n for n in significant if int(rows[n]["wins"]) < int(rows[n]["losses"])]) or "none", source)
    for name in ("before", "after"):
        put(f"scaled_constraints_near_{name}", sum(r[f"median_gap_{name}"] != "" and float(r[f"median_gap_{name}"]) <= 0.01 for r in rows.values()), source)
        for n in ("RC18", "RC25"):
            put(f"scaled_constraints_{n.lower()}_{name}", rows[n][f"near_{name}"], source)
    put("scaled_constraints_rc25_wins", rows["RC25"]["wins"], source)
    put("scaled_constraints_rc25_losses", rows["RC25"]["losses"], source)


def success_by_step(names):
    """Share of better copies by step size for the problems that the local search brought near the best known value."""
    source = "success_by_step_summary.csv"
    shares = {(r["problem"], float(r["step"])): float(r["better_share"]) for r in read(source)}
    steps = sorted({step for _, step in shares}, reverse=True)
    write("success_by_step", [row(marks(PROBLEMS[n]), PROBLEMS[n].dimension, *(f"{100 * shares[n, step]:.0f}" for step in steps)) for n in names])
    target = Settings().target_success
    largest = {n: max((step for step in steps if shares[n, step] > target), default=0.0) for n in names}
    put("success_largest_step", power(max(largest.values()), 1), source)
    never = [n for n in names if largest[n] == 0.0]
    put("success_never", len(never), source)
    put("success_never_problems", listing(never), source)
    put("success_highest_above", f"{100 * max(shares[n, step] for n in names for step in steps if step > max(largest.values())):.0f}", source)


ENVIRONMENTS = (("numpy-kernels", "NumPy without newer processor instructions"), ("blas-kernel", "Other kernel of the linear algebra library"),
                ("math-library", "Other functions of the C library"), ("all-changed", "The three changes together"),
                ("older-packages", "Python 3.10.11 and NumPy 1.24.0"), ("linux", "Linux, Debian 13"),
                ("other-computer", "Other computer"))


def environments():
    rows, source = read("environments.csv"), "environments.csv"
    lines, labels = [], dict(ENVIRONMENTS)
    present = {r["environment"] for r in rows}
    for name in [n for n in labels if n in present] + sorted(present - set(labels)):
        label = labels.get(name, name)
        for r in rows:
            if r["environment"] != name:
                continue
            b, n, both = BUDGETS[r["budget"]], int(r["runs_compared"]), int(r["both_feasible"])
            key = name.replace("-", "_")
            put(f"{key}_{b}_identical", f"{100 * int(r['identical']) / n:.0f}", source)
            put(f"{key}_{b}_same_feasibility", f"{100 * int(r['same_feasibility']) / n:.0f}", source)
            put(f"{key}_{b}_objective", f"{100 * int(r['objective_within_0.01']) / both:.0f}" if both else "--", source)
            put(f"{key}_{b}_feasible", r["feasible_in_most_runs"], source)
            put(f"{key}_{b}_near", r["near_best_known"], source)
            put(f"{key}_{b}_rc06", r["RC06_feasible_runs"], source)
            lines.append(row(label, {"1k": "$10^3$", "10k": "$10^4$", "100k": "$10^5$"}[b], n, r["identical"], r["same_feasibility"], both,
                             r["objective_within_1e-6"], r["objective_within_0.01"], r["feasible_in_most_runs"], r["RC06_feasible_runs"]))
    write("environments", lines)
    middle = [r for r in rows if r["budget"] == "10000"]
    for key, column in (("feasible", "feasible_in_most_runs"), ("near", "near_best_known"), ("rc06", "RC06_feasible_runs")):
        counts = [int(r[column]) for r in middle]
        put(f"lowest_{key}_other_environment", min(counts), source)
        put(f"highest_{key}_other_environment", max(counts), source)
    put("lowest_same_feasibility", min(math.floor(100 * int(r["same_feasibility"]) / int(r["runs_compared"])) for r in middle), source)
    put("changed_majorities", listing(sorted({n for r in middle for n in r["problems_with_another_majority"].split()})), source)
    identical = [100 * int(r["identical"]) / int(r["runs_compared"]) for r in middle]
    put("lowest_identical", f"{min(identical):.0f}", source)
    put("highest_identical", f"{max(identical):.0f}", source)
    put("other_environments", len(middle), source)


def timing():
    if not (RESULTS / "timing.csv").exists():
        return
    rows, source = read("timing.csv"), "timing.csv"
    lines, medians = [], {}
    for method, (label, _) in METHODS.items():
        mine = [r for r in rows if r["method"] == method]
        seconds = [float(r["median_seconds"]) for r in mine]
        share = [float(r["median_problem_seconds"]) / float(r["median_seconds"]) for r in mine]
        worst = max(mine, key=lambda r: float(r["median_seconds"]))
        put(f"{method}_seconds", f"{statistics.median(seconds):.2f}", source)
        put(f"{method}_seconds_largest", f"{max(seconds):.2f}", source)
        put(f"{method}_seconds_largest_problem", worst["problem"], source)
        put(f"{method}_problem_share", f"{100 * statistics.median(share):.0f}", source)
        put(f"{method}_timed_runs", mine[0]["runs"], source)
        put(f"{method}_under_one_second", sum(s < 1 for s in seconds), source)
        medians[method] = statistics.median(seconds)
        if method == "clonalopt":
            put("clonalopt_mostly_problem", listing([r["problem"] for r, part in zip(mine, share) if part > 0.5]), source)
        lines.append(row(label, mine[0]["runs"], f"{min(seconds):.3f}", f"{statistics.median(seconds):.3f}", f"{max(seconds):.3f}",
                         worst["problem"], f"{100 * statistics.median(share):.0f}"))
    write("timing", lines)
    optimizers = [v for method, v in medians.items() if method != "random"]
    put("lowest_optimizer_seconds", f"{min(optimizers):.2f}", source)
    put("highest_optimizer_seconds", f"{max(optimizers):.2f}", source)
    rows, source = read("timing_complexity.csv"), "timing_complexity.csv"
    t1, t2 = (statistics.mean(float(r[c]) for r in rows) for c in ("problem_seconds", "seconds"))
    put("complexity_t1", f"{t1:.2f}", source)
    put("complexity_t2", f"{t2:.2f}", source)
    put("complexity_ratio", f"{(t2 - t1) / t1:.1f}", source)
    lines = []
    for name in ("evaluations", "runs"):
        put(f"simulation_{name}", thousands(read("timing_simulation.csv")[0][name]), "timing_simulation.csv")
    for r in read("timing_simulation.csv"):
        total, inside = float(r["median_seconds"]), float(r["median_problem_seconds"])
        put(f"simulation_{r['steps']}_seconds", f"{total:.1f}", "timing_simulation.csv")
        put(f"simulation_{r['steps']}_search", f"{total - inside:.2f}", "timing_simulation.csv")
        put(f"simulation_{r['steps']}_share", f"{100 * inside / total:.0f}", "timing_simulation.csv")
        put(f"simulation_{r['steps']}_milliseconds", f"{float(r['milliseconds_per_evaluation']):.1f}", "timing_simulation.csv")
        lines.append(row(thousands(r["steps"]), f"{float(r['milliseconds_per_evaluation']):.2f}", f"{total:.2f}", f"{inside:.2f}",
                         f"{total - inside:.2f}", f"{100 * inside / total:.0f}"))
    write("timing_simulation", lines)
    machine = json.loads((RESULTS / "machine.json").read_text(encoding="utf-8"))
    for key in ("processor", "cores", "logical_processors", "memory_gb", "os", "python", "numpy", "blas", "blas_kernel",
                "threadpoolctl", "scipy", "pymoo", "cma"):
        put(f"machine_{key}", machine[key], "machine.json")


def examples():
    source = "paper/figures/rc_example.json"
    rc = json.loads((PAPER / "figures" / "rc_example.json").read_text(encoding="utf-8"))
    put("ladder_budget", thousands(rc["budget"]), source)
    put("ladder_largest_error", f"{100 * rc['largest_relative_error']:.1f}", source)
    put("ladder_held_out", f"{rc['held_out_error_percent']:.2f}", source)
    put("ladder_objective_ratio", f"{rc['objective'] / rc['reference']:.6f}", source)
    data = rc_ladder.load_data()
    source = "clonalopt/src/clonalopt/data/rc_ladder.json"
    put("ladder_frequencies", len(data["frequencies"]), source)
    put("ladder_calibration", len(data["calibration"]), source)
    put("ladder_held_out_points", len(data["held_out"]), source)
    source = "paper/figures/rc_example.json"
    for name, entry in rc["values"].items():
        put(f"ladder_{name}_true", f"{entry['true']:.3f}", source)
        put(f"ladder_{name}_fitted", f"{entry['fitted']:.3f}", source)
    source = "paper/figures/interface_run.json"
    run = json.loads((PAPER / "figures" / "interface_run.json").read_text(encoding="utf-8"))
    results = run["results"]
    best = min((r for r in results if r["feasible"]), key=lambda r: r["f"])
    put("beam_runs", len(results), source)
    put("beam_budget", thousands(run["budget"]), source)
    put("beam_feasible", sum(r["feasible"] for r in results), source)
    put("beam_best", f"{best['f']:.7f}", source)
    put("beam_best_gap", power(best["gap"]), source)
    put("beam_worst_gap", power(max(r["gap"] for r in results)), source)


def tests():
    """Number of automated tests of both packages."""
    folders = (("library_tests", "rwcop"), ("tool_tests", "clonalopt"))
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    running = [subprocess.Popen(command, cwd=ROOT / folder, stdout=subprocess.PIPE, text=True) for _, folder in folders]
    for (name, folder), process in zip(folders, running):
        put(name, int(re.search(r"^(\d+) tests collected", process.communicate()[0], re.M).group(1)), f"{folder}/tests")


def acceptance():
    """New designs that differential evolution accepts on the problems where separate constraints stop it."""
    rows, source = read("acceptance.csv"), "acceptance.csv"
    total = {}
    for r in rows:
        counts = total.setdefault((int(r["problem"]), r["handling"]), [0, 0])
        counts[0] += int(r["accepted"])
        counts[1] += int(r["new_designs"])
    rare = [k for k in P.DEVELOPMENT_PROBLEMS if total[k, "each"][0] < 1e-4 * total[k, "each"][1]]
    put("acceptance_problems", listing(f"RC{k:02d}" for k in rare), source)
    put("acceptance_separate", sum(total[k, "each"][0] for k in rare), source)
    put("acceptance_designs", thousands(sum(total[k, "each"][1] for k in rare)), source)
    shares = [100 * total[k, "mean"][0] / total[k, "mean"][1] for k in rare]
    put("acceptance_mean_smallest", f"{min(shares):.0f}", source)
    put("acceptance_mean_largest", f"{max(shares):.0f}", source)


def main():
    library()
    settings()
    table = totals()
    by = per_problem()
    repeated()
    lower_values(by, comparison(table))
    control()
    variants(table)
    selection()
    acceptance()
    other_rules()
    failures(by)
    scaled_constraints()
    environments()
    timing()
    examples()
    tests()
    with open(PAPER / "numbers.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["name", "value", "source"])
        writer.writerows([name, *numbers[name]] for name in sorted(numbers))
    print(f"{len(numbers)} numbers and {len(list(TABLES.glob('*.tex')))} tables written to {PAPER}")


if __name__ == "__main__":
    main()
