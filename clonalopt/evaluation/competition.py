# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Position of clonalopt among the eight algorithms of the 2020 competition on the suite.

The organizers of the competition published the objective and the mean constraint violation at the end
of all 25 runs of every algorithm on the 57 problems, with the evaluation budgets of the suite, in the
file "Code used For Ranking.zip" of their repository
https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation. The repository states no license, so
the file is not part of this repository. This script downloads it (210,894 bytes) from a fixed commit,
checks its SHA-256 checksum and compares the runs with those of the released settings at the same
budgets, the columns f_end and v_end of results/runs_released.csv. Later changes of the repository have
no effect.

The published runs do not all belong to the problems as the official code defines them now. The three
problems of LEFT_OUT are therefore not compared, and all counts, tests and measures of the comparison
refer to the other 54 problems. Only the recomputed measure, as the published one, and
measure_all_problems use all 57.

results/competition.csv, one row per algorithm
    algorithm, entry            name and number of the entry in the competition
    feasible_in_most_runs, near_best_known, feasible_rate
                                as in totals.csv
    published_measure           performance measure published by the organizers for the eight algorithms
    recomputed_measure          the same measure computed by this script, as a check
    measure                     the measure for the eight algorithms and clonalopt together, over the
                                compared problems
    measure_all_problems        the same over all 57 problems
    clonalopt_better, no_significant_difference, clonalopt_worse
                                problems by the result of the two-sided Wilcoxon rank-sum test of the
                                25 + 25 runs with Holm's correction over these problems. Feasible runs
                                as good as the best one up to a relative difference of 1e-6 count as
                                equal, because six of the eight files give seven or eight digits
results/competition_problems.csv, one row per problem
    compared                    False for the problems of LEFT_OUT, otherwise True
    lowest_published            lowest objective of all feasible published runs (empty without one)
    <algorithm>_feasible_runs   feasible runs of the 25
    <algorithm>_median_gap      gap of the median run as in problems.csv (empty when it is not feasible)
    <algorithm>_runs_below      feasible runs with an objective below the best known value f* by more than
                                1e-6 max(1, |f*|). For the problems of LEFT_OUT they belong to another version

Usage, from the clonalopt folder:
    python -m evaluation.competition
    python -m evaluation.competition --from-zip FILE    use a copy of the file, without internet
"""

import argparse
import hashlib
import http.client
import io
import math
import re
import sys
import urllib.request
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path

from rwcop.official_data import COMMIT, REPOSITORY

from .summarize import (PROBLEMS, REFERENCE, TIE, competition_measure, gap, holm, median_run, near, outcomes, rank_sum,
                        share_won, write)

ZIP_NAME = "Code used For Ranking.zip"
ZIP_SHA256 = "2f873f3ac90f67a8375730c490cb0a543eee47547181b610ee5507cbd711e291"
ADDRESS = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{ZIP_NAME.replace(' ', '%20')}"
ENTRIES = {
    "SASS": ("COM109", "SASS.xlsx", 0.0773),
    "COLSHADE": ("E-24586", "COLSHADE.xlsx", 0.1108),
    "sCMAgES": ("COM108", "sCMAgES.xlsx", 0.1713),
    "BPMAgES": ("E-24443", "BiPop.xlsx", 0.2321),
    "EnMODE": ("E-24363", "EnMODE.xlsx", 0.2728),
    "VMCH": ("E-24594", "VMCH.xlsx", 0.2764),
    "DEQL": ("E-24537", "DEQL.xlsx", 0.5652),
    "FCHA": ("E-24191", "FCHA.xlsx", 0.8601),
}
"""{algorithm: (entry of the competition, file, published performance measure)}, best measure first."""

LEFT_OUT = {
    22: "All runs of DEQL have objectives from -0.0474 to -0.0365. The objective depends on the numbers of "
        "teeth only, and no combination within the bounds gives less than 0.523.",
    28: "SASS, sCMAgES, BPMAgES, DEQL and FCHA report bearings with 4 balls. The official code allows no "
        "fewer than 5.",
    30: "BPMAgES reports the optimum for continuous variables. The official code rounds the number of coils "
        "and takes the wire diameter from a table.",
}
"""Problems that are not compared, because published runs of them belong to another version."""

RUNS = 25
CELL = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def obtain(path=None) -> bytes:
    """Content of the published file, from ``path`` or from the internet."""
    try:
        if path is not None:
            content = Path(path).read_bytes()
        else:
            with urllib.request.urlopen(ADDRESS, timeout=60) as answer:
                content = answer.read()
    except (OSError, http.client.HTTPException) as exc:
        raise SystemExit(f"{ZIP_NAME} could not be read from {path or ADDRESS}: {exc}\n"
                         "The option --from-zip FILE uses a copy of the file.") from exc
    if hashlib.sha256(content).hexdigest() != ZIP_SHA256:
        raise SystemExit(f"{path or ADDRESS} does not have the expected SHA-256 checksum of {ZIP_NAME}")
    return content


def sheet(workbook, number):
    """Rows of numbers of one worksheet; text such as "nan" becomes a floating-point value."""
    book = zipfile.ZipFile(io.BytesIO(workbook))
    texts = []
    if "xl/sharedStrings.xml" in book.namelist():
        texts = ["".join(t.text or "" for t in item.iter(CELL + "t"))
                 for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml")).iter(CELL + "si")]
    rows = []
    for line in ElementTree.fromstring(book.read(f"xl/worksheets/sheet{number}.xml")).iter(CELL + "row"):
        cells = {}
        for c in line.iter(CELL + "c"):
            v, column = c.find(CELL + "v"), 0
            for letter in re.match("[A-Z]+", c.get("r")).group():
                column = 26 * column + ord(letter) - 64
            if v is not None:
                cells[column - 1] = float(texts[int(v.text)] if c.get("t") == "s" else v.text)
        rows.append([cells[k] for k in range(len(cells))])
    return rows


def usable(f, v):
    """Outcome of a published run. One entry holds "nan" for the problems that it did not solve.

    A missing violation, and a missing objective of a run without a violation, count as a failed run
    with an infinite violation.
    """
    missing = math.isnan(v) or (math.isnan(f) and v == 0.0)
    return (math.inf if math.isnan(f) else f), (math.inf if missing else v)


def published_runs(content):
    """{algorithm: {problem: [(f, v) by run]}} of the file with the published runs."""
    archive, runs = zipfile.ZipFile(io.BytesIO(content)), {}
    for algorithm, (_, name, _) in ENTRIES.items():
        workbook = archive.read(f"Code used For Ranking/{name}")
        f, v = sheet(workbook, 1), sheet(workbook, 2)
        if any(len(s) != RUNS or any(len(line) != len(PROBLEMS) for line in s) for s in (f, v)):
            raise SystemExit(f"{name} does not hold {RUNS} runs of {len(PROBLEMS)} problems")
        runs[algorithm] = {k: [usable(f[r][k - 1], v[r][k - 1]) for r in range(RUNS)] for k in PROBLEMS}
    return runs


def compare(released, published):
    """Rows of competition.csv and competition_problems.csv."""
    methods = {"clonalopt": released, **published}
    levels = {m: {"end": runs} for m, runs in methods.items()}
    compared = [k for k in PROBLEMS if k not in LEFT_OUT]
    together, everywhere = competition_measure(levels, "end", compared), competition_measure(levels, "end")
    alone = competition_measure({m: levels[m] for m in published}, "end")
    rows = []
    for m, runs in methods.items():
        feasible = {k: sum(v == 0.0 for _, v in runs[k]) for k in compared}
        entry, _, score = ENTRIES.get(m, ("", "", ""))
        row = {"algorithm": m, "entry": entry, "feasible_in_most_runs": sum(2 * c > RUNS for c in feasible.values()),
               "near_best_known": sum(near(k, median_run(runs[k])) for k in compared),
               "feasible_rate": sum(feasible.values()) / (RUNS * len(compared)), "published_measure": score,
               "recomputed_measure": alone.get(m, ""), "measure": together[m], "measure_all_problems": everywhere[m],
               "clonalopt_better": "", "no_significant_difference": "", "clonalopt_worse": ""}
        if m != "clonalopt":
            adjusted = holm([rank_sum(released[k], runs[k]) for k in compared])
            won = [share_won(released[k], runs[k]) for k in compared]
            row["clonalopt_better"] = sum(q <= 0.05 and s > 0.5 for q, s in zip(adjusted, won))
            row["no_significant_difference"] = sum(q > 0.05 for q in adjusted)
            row["clonalopt_worse"] = len(won) - row["clonalopt_better"] - row["no_significant_difference"]
        rows.append(row)
    problems = []
    for k, p in PROBLEMS.items():
        line = {"problem": p.id, "budget": p.max_evaluations, "compared": k not in LEFT_OUT,
                "lowest_published": min((f for runs in published.values() for f, v in runs[k] if v == 0.0), default="")}
        for m, runs in methods.items():
            line[f"{m}_feasible_runs"] = sum(v == 0.0 for _, v in runs[k])
        for m, runs in methods.items():
            g = gap(k, median_run(runs[k]))
            line[f"{m}_median_gap"] = "" if g is None else g
        limit = REFERENCE[k] - TIE * max(1.0, abs(REFERENCE[k]))
        for m, runs in methods.items():
            line[f"{m}_runs_below"] = sum(v == 0.0 and f < limit for f, v in runs[k])
        problems.append(line)
    return rows, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-zip", metavar="FILE", help=f"copy of {ZIP_NAME}")
    args = ap.parse_args(argv)
    published = published_runs(obtain(args.from_zip))
    released = outcomes("released", ["end"])["released"]["end"]
    rows, problems = compare(released, published)
    for row in rows:
        if row["entry"] and abs(row["recomputed_measure"] - row["published_measure"]) > 0.00005001:
            raise SystemExit(f"the measure of {row['algorithm']} differs from the published one")
    write("competition.csv", rows)
    write("competition_problems.csv", problems)


if __name__ == "__main__":
    sys.exit(main())
