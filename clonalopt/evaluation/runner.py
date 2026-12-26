# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Runs lists of tasks in parallel and stores one row per run in results/runs_<name>.csv.

Columns of these files:
    label        what was run (settings variant or method with its options)
    problem      number of the problem, 1 to 57
    run          index of the run, from 0
    options (file runs_comparison.csv only)
                 the method with its options
    f_B, v_B     objective and mean constraint violation of the best design after B evaluations;
                 v = 0 marks a feasible design, and both are inf before any usable result
    f_end, v_end the same at the end of the run (after ``used`` evaluations)
    used         evaluations used
    failed       evaluations whose objective or constraint values were not all finite
    generations, scale, initial, clones, gradients, repair, newcomers (clonalopt only)
                 generations completed, step scale after the last generation, and evaluations used
                 for each purpose
    design_100000, design_end (file runs_released.csv only)
                 variables of the best design after 100,000 evaluations and at the end of the run,
                 separated by spaces
    status       "ok", or the error that ended the run

Run times are not stored here, because parallel runs slow each other down; ``evaluation.timing``
measures them. The files are therefore identical when a study is repeated in the same numerical
environment. While an experiment runs, finished rows are kept in results/runs_<name>.partial, and
an interrupted experiment continues from there. Stored runs are not repeated. After a change of the
code, the files must therefore be deleted before the experiments are repeated.
"""

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _name in THREAD_VARIABLES:
    os.environ.setdefault(_name, "1")

import rwcop  # noqa: E402
from rwcop.budget import CountedProblem  # noqa: E402
from rwcop.official_data import PROBLEMS_WITH_TABLES, DataUnavailable, ensure_tables  # noqa: E402

from .environments import apply_math_switch  # noqa: E402
from .methods import EVALUATION_PURPOSES, search  # noqa: E402
from .protocol import options_label, run_stream  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
KEY = ("label", "problem", "run")


def fetch_tables(problems):
    """Download the official data tables once, before several processes need them for one of ``problems``."""
    if set(problems) & set(PROBLEMS_WITH_TABLES):
        try:
            ensure_tables()
        except DataUnavailable as exc:
            raise SystemExit(str(exc)) from None


def execute(task):
    """One run. ``task`` has label, problem, run, method, options, stream (the method whose random
    streams are used), levels, budget, keep_design and keep_options."""
    apply_math_switch()
    problem = rwcop.get_problem(task["problem"])
    budget, levels = task["budget"], task["levels"]
    counted = CountedProblem(problem, budget, tuple(level / budget for level in levels))
    usage, last = {}, []

    def callback(info):
        last[:] = [info.generation, info.scale]

    status = "ok"
    try:
        search(task["method"], counted, run_stream(task["problem"], task["run"], task["stream"]),
               task["options"], callback, usage)
    except Exception as exc:  # recorded; the other tasks continue
        status = f"{type(exc).__name__}: {exc}"[:300]
    records = {r.evaluations: r for r in counted.finish()}
    row = {name: task[name] for name in KEY}
    if task["keep_options"]:
        row["options"] = options_label(task["method"], task["options"])
    for level in levels:
        row[f"f_{level}"], row[f"v_{level}"] = repr(records[level].f), repr(records[level].violation)
    row.update(f_end=repr(counted.best_f), v_end=repr(counted.best_violation), used=counted.used, failed=counted.failed)
    if task["method"] == "clonalopt":
        row["generations"], row["scale"] = (last[0], repr(last[1])) if last else (0, "1.0")
        row.update({name: usage.get(name, 0) for name in EVALUATION_PURPOSES})
    if task["keep_design"]:
        for name, x in (("design_100000", records[100_000].x), ("design_end", counted.best_x)):
            row[name] = "" if x is None else " ".join(repr(float(t)) for t in x)      # empty after an error at the start
    row["status"] = status
    return row


def read_rows(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def stored_rows(final, partial):
    """Rows of the finished runs. An interruption can leave an incomplete last row in the partial
    file; the file is then written again without that row, and the run is repeated."""
    kept = [r for r in read_rows(partial) if r.get("status")]
    if len(kept) < len(read_rows(partial)) or (partial.exists() and not partial.read_bytes().endswith(b"\n")):
        if kept:
            _write(partial, kept)
        else:
            partial.unlink()
    return {_key(r): r for r in read_rows(final) + kept}


def _key(row):
    return row["label"], int(row["problem"]), int(row["run"])


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_tasks(name, tasks, workers, folder=RESULTS):
    """Run the tasks that are not stored yet and write runs_<name>.csv in the order of ``tasks``.
    Stored runs that ended with an error or were made with other options are repeated."""
    folder.mkdir(parents=True, exist_ok=True)
    final, partial = folder / f"runs_{name}.csv", folder / f"runs_{name}.partial"
    rows = {key: row for key, row in stored_rows(final, partial).items() if row["status"] == "ok"}
    for t in tasks:
        key = t["label"], t["problem"], t["run"]
        if t["keep_options"] and key in rows and rows[key].get("options") != options_label(t["method"], t["options"]):
            del rows[key]
    todo = [t for t in tasks if (t["label"], t["problem"], t["run"]) not in rows]
    # Long runs first, so that no long run is left alone at the end.
    todo.sort(key=lambda t: -(rwcop.get_problem(t["problem"]).dimension + 20) * t["budget"])
    print(f"{name}: {len(todo)} of {len(tasks)} runs to do with {workers} workers", flush=True)
    fetch_tables(t["problem"] for t in todo)
    start = shown = time.perf_counter()
    if todo:
        new = not partial.exists()
        with open(partial, "a", newline="", encoding="utf-8") as fh, ProcessPoolExecutor(workers) as pool:
            writer = None
            for i, future in enumerate(as_completed([pool.submit(execute, t) for t in todo]), 1):
                row = {k: str(v) for k, v in future.result().items()}
                rows[_key(row)] = row
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
                    if new:
                        writer.writeheader()
                writer.writerow(row)
                fh.flush()
                if time.perf_counter() - shown > 60 or i == len(todo):
                    shown = time.perf_counter()
                    print(f"{name}: {i} of {len(todo)} done after {shown - start:.0f} s", flush=True)
        _write(final, [rows[t["label"], t["problem"], t["run"]] for t in tasks])
        partial.unlink()
    errors = sum(r["status"] != "ok" for r in rows.values())
    print(f"{name}: complete, {errors} runs with an error", flush=True)
    return final
