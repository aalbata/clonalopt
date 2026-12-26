# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Repeat the analysis, the tests, a sample of the runs or the whole study of the clonalopt paper.

Install the pinned packages and both packages of this repository first, from the folder of this file:
    pip install -r requirements.txt
    pip install ./rwcop ./clonalopt

python reproduce.py
    Computes the tables of results, the figures and numbers.csv again from the stored runs and compares
    each file with the stored copy, the pictures by their pixels. Only one run is repeated, the circuit example
    of the paper with 10,000 evaluations. On another computer it can end with other last digits.

python reproduce.py tests
    Runs the tests of both packages.

python reproduce.py sample --runs 40 --workers 12
    Repeats 40 stored runs, chosen at random from all experiments, for their first 10,000
    evaluations and compares them with the stored results. In the numerical environment of
    clonalopt/evaluation/results/machine.json all of them are identical. Elsewhere some runs
    differ, because the last digit of some operations depends on the processor and the libraries.

python reproduce.py study --workers 12
    Repeats all experiments, downloading the official data tables when they are not installed. The
    stored results are moved to clonalopt/evaluation/results_stored first. Then every new file of
    runs is compared with the stored one, and the analysis is repeated. Run times, and the numbers
    derived from them, always differ. README.md states how long this takes.

The comparison with the published runs of the 2020 competition needs a file of the organizers, which
is not included. It is repeated by the study and, without the study, by the command
"python -m evaluation.competition" in the folder clonalopt, which downloads the file (211 KB).

Two parts need other software and are not repeated here: the picture of the page
(clonalopt/tools/screenshot.py, which needs Microsoft Edge or Google Chrome) and the comparison
with the official code of the suite (rwcop/README.md, which needs GNU Octave or MATLAB).
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOL = ROOT / "clonalopt"
RESULTS = TOOL / "evaluation" / "results"
STORED = TOOL / "evaluation" / "results_stored"
PAPER = ROOT / "paper"
SOURCES = [ROOT / "rwcop" / "src", TOOL / "src", TOOL]

RESULT_FILES = ("problems.csv", "totals.csv", "repeated_runs.csv", "repeated_populations.csv", "comparison.csv",
                "ranks.csv", "control.csv", "variants.csv", "overall.csv", "selection.csv", "draws.csv",
                "environments.csv", "effort.csv", "local_search_summary.csv", "success_by_step_summary.csv",
                "scaled_constraints_summary.csv", "robustness.csv")
SAMPLE_BUDGET = 10_000
# The environments that evaluation.environments repeats on Windows. The other files of this kind come
# from other installations and are kept.
CHANGED_HERE = {"numpy-kernels", "blas-kernel", "math-library", "all-changed"}


def step(arguments, folder):
    """Run ``python arguments`` in ``folder``."""
    command = [sys.executable, *map(str, arguments)]
    print("$ python", " ".join(str(a) for a in arguments), f"(in {folder.relative_to(ROOT)})", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([*map(str, SOURCES), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    subprocess.run(command, cwd=folder, env=env, check=True)


def content(path):
    """What is compared of a file: the pixels of a picture and all bytes of any other file."""
    if path.suffix != ".png":
        return path.read_bytes()
    from PIL import Image

    with Image.open(path) as picture:
        return repr(picture.size).encode() + picture.convert("RGBA").tobytes()


def digests(paths):
    return {path: hashlib.sha256(content(path)).hexdigest() for path in paths if path.exists()}


def derived_files(results=RESULTS):
    """Files that the analysis writes. The picture of the page and its record come from another tool."""
    other = {"interface.png", "interface_run.json"}
    papers = [p for folder in ("figures", "tables") for p in sorted((PAPER / folder).glob("*")) if p.name not in other]
    return [results / name for name in RESULT_FILES] + papers + [PAPER / "numbers.csv"]


def analysis(stored=RESULTS):
    before = {RESULTS / path.name if path.parent == stored else path: digest
              for path, digest in digests(derived_files(stored)).items()}
    step(["-m", "evaluation.summarize"], TOOL)
    step(["-m", "evaluation.robustness"], TOOL)
    step(["scripts/figures.py"], PAPER)
    step(["scripts/make_tables.py"], PAPER)
    after = digests(derived_files(RESULTS))
    different = sorted(set(before) ^ set(after)) + [p for p in before if p in after and before[p] != after[p]]
    print(f"\n{len(after) - len(different)} of {len(after)} files are identical to the stored copies.")
    for path in different:
        print("differs:", path.relative_to(ROOT))
    if different:
        print("The figures also depend on the version of Matplotlib.")
    return 1 if different else 0


def tests():
    failed = []
    for folder in (ROOT / "rwcop", TOOL):
        try:
            step(["-m", "pytest", "-q"], folder)
        except subprocess.CalledProcessError:
            failed.append(folder.name)
    print(f"\nSome tests of {' and '.join(failed)} did not pass. The messages above name them." if failed
          else "\nAll tests of both packages passed, apart from those reported as skipped.")
    return 1 if failed else 0


def sample(count, workers, seed):
    """Repeat ``count`` stored runs for SAMPLE_BUDGET evaluations and compare them."""
    sys.path[:0] = map(str, SOURCES)
    os.environ["PYTHONPATH"] = os.pathsep.join([*map(str, SOURCES), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    from concurrent.futures import ProcessPoolExecutor

    from evaluation import runner, study
    from clonalopt.environment import environment

    names = [name for name in study.EXPERIMENTS if name != "short"]
    tasks = [(name, task) for name in names for task in study.experiment(name)]
    count = min(count, len(tasks))
    chosen = random.Random(seed).sample(tasks, count)
    levels = (1_000, SAMPLE_BUDGET)
    stored = {}
    for name in {name for name, _ in chosen}:
        for row in runner.read_rows(RESULTS / f"runs_{name}.csv"):
            stored[name, row["label"], int(row["problem"]), int(row["run"])] = row
    repeated = [dict(task, levels=levels, budget=SAMPLE_BUDGET, keep_design=False) for _, task in chosen]
    runner.fetch_tables(task["problem"] for task in repeated)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(runner.execute, repeated))
    errors = [row["status"] for row in rows if row["status"] != "ok"]
    if errors:
        raise SystemExit(f"{len(errors)} of {count} runs ended with an error, the first with {errors[0]}")
    identical = feasibility = 0
    for (name, task), row in zip(chosen, rows):
        old = stored[name, task["label"], task["problem"], task["run"]]
        same = all(row[key] == old[key] for level in levels for key in (f"f_{level}", f"v_{level}"))
        identical += same
        feasibility += all((float(row[f"v_{b}"]) == 0.0) == (float(old[f"v_{b}"]) == 0.0) for b in levels)
        if not same:
            print(f"differs: {name}, {task['label']}, problem {task['problem']}, run {task['run']}")
    machine = json.loads((RESULTS / "machine.json").read_text(encoding="utf-8"))
    here = environment()
    print(f"\n{identical} of {count} repeated runs are identical to the stored runs, and {feasibility} of {count} "
          "agree on whether the design is feasible.")
    print("stored runs:  ", ", ".join(f"{k} {machine[k]}" for k in ("processor", "os", "python", "numpy", "blas", "blas_kernel")))
    print("this computer:", ", ".join(f"{k} {here[k]}" for k in ("processor", "system", "python", "numpy", "blas", "blas_kernel")))
    return 0


def study(workers):
    """Repeat every experiment and compare the new runs with the stored ones."""
    if STORED.exists():
        raise SystemExit(f"{STORED.relative_to(ROOT)} exists already; move it away and start again.")
    RESULTS.rename(STORED)
    RESULTS.mkdir()
    for path in STORED.glob("runs_environment_*.csv"):
        if path.stem.removeprefix("runs_environment_") not in CHANGED_HERE:
            (RESULTS / path.name).write_bytes(path.read_bytes())
    step(["-m", "evaluation.study", "all", "--workers", workers], TOOL)
    step(["-m", "evaluation.diagnosis", "--workers", workers], TOOL)
    if sys.platform.startswith("win"):
        step(["-m", "evaluation.environments", "--workers", workers], TOOL)
    step(["-m", "evaluation.acceptance", "--workers", workers], TOOL)
    step(["-m", "evaluation.lower_values"], TOOL)
    step(["-m", "evaluation.timing"], TOOL)
    step(["-m", "evaluation.competition"], TOOL)
    print()
    for path in sorted([*STORED.glob("runs_*.csv"), *(STORED / f"{name}.csv" for name in ("local_search", "success_by_step", "scaled_constraints", "acceptance", "lower_values"))]):
        new = RESULTS / path.name
        if not new.exists():
            print(f"{path.name}: not repeated on this system")
            continue
        old_rows, new_rows = path.read_text(encoding="utf-8").splitlines(), new.read_text(encoding="utf-8").splitlines()
        same = sum(a == b for a, b in zip(old_rows[1:], new_rows[1:]))
        kept = path.stem.startswith("runs_environment_") and path.stem.removeprefix("runs_environment_") not in CHANGED_HERE
        print(f"{path.name}: " + ("stored file kept, made on another installation" if kept
                                  else f"{same} of {len(old_rows) - 1} rows identical"))
    return analysis(STORED)


def main(argv=None):
    sys.path.insert(0, str(TOOL))
    from evaluation.options import add_workers, at_least_one

    parser = argparse.ArgumentParser(description="Repeat the results of the clonalopt paper.")
    parser.add_argument("part", nargs="?", default="analysis", choices=("analysis", "tests", "sample", "study"))
    parser.add_argument("--runs", type=at_least_one, default=40, help="number of runs repeated by 'sample'")
    add_workers(parser)
    parser.add_argument("--seed", type=int, default=1, help="seed of the random choice of runs for 'sample'")
    args = parser.parse_args(argv)
    try:
        if args.part == "sample":
            return sample(args.runs, args.workers, args.seed)
        if args.part == "study":
            return study(args.workers)
        return tests() if args.part == "tests" else analysis()
    except subprocess.CalledProcessError:
        raise SystemExit("The last step ended with an error, which is described above.") from None


if __name__ == "__main__":
    sys.exit(main())
