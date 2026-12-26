# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Run times, measured one run at a time with nothing else running.

methods     Every method of the comparison on all 57 problems with BUDGET evaluations; clonalopt has
            REPETITIONS runs per problem and every other method OTHER_REPETITIONS. Writes
            results/timing.csv.
complexity  clonalopt on all 57 problems with COMPLEXITY_BUDGET evaluations, one run per problem, for the
            times T1 (problem functions) and T2 (whole run) that the rules of the suite ask for.
            Writes results/timing_complexity.csv.
simulation  The search time of clonalopt on the vehicle suspension of examples/suspension.py with
            simulations of increasing length. Writes results/timing_simulation.csv.

What is timed is one call of the search method, from its first random number to the end of the
budget, including the evaluation counter and the calls of the problem functions. Starting Python,
importing packages, reading or downloading the data tables and the browser interface are not
included; an untimed run of 300 evaluations before the first measurement loads everything that is
needed. No evaluation is made after the search. The time inside the problem's own evaluation
function is recorded separately, and the rest is the time of the method.

results/machine.json describes the computer and the numerical environment. Windows can place a program
that has no window on the slower cores of a processor; the script asks it not to, so that the times do
not depend on how the script was started ("power_throttling" in machine.json).

Columns of timing.csv: method, problem, dimension, constraints, evaluations, runs, median_seconds,
smallest_seconds, largest_seconds, median_problem_seconds.
Columns of timing_complexity.csv: problem, evaluations, problem_seconds, seconds.
Columns of timing_simulation.csv: steps (time steps of one simulation), evaluations, runs,
milliseconds_per_evaluation, median_seconds, median_problem_seconds.

Usage, from the clonalopt folder, on mains power and without other programs:
    python -m evaluation.timing
"""

import argparse
import csv
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from .runner import RESULTS  # sets the thread variables before NumPy loads

import numpy as np

import rwcop
from rwcop.budget import CountedProblem

from clonalopt.environment import environment

from . import protocol as P
from .methods import search
from .study import chosen_options

BUDGET = 10_000
REPETITIONS = 11
OTHER_REPETITIONS = 3
COMPLEXITY_BUDGET = 100_000
SIMULATION_BUDGET = 2_000
SIMULATION_REPETITIONS = 5
SIMULATION_STEPS = (200, 1_000, 5_000)
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def full_speed() -> str:
    """Ask Windows to run this program on the fast cores of a processor that also has slower ones."""
    if not sys.platform.startswith("win"):
        return "not used"
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = (wintypes.ULONG * 3)(1, 1, 0)     # structure version 1; execution speed; throttling off
    done = kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))
    return "off" if done else "on"


def machine() -> dict:
    """Processor, memory, operating system and numerical environment of this computer."""
    info = {"processor": platform.processor(), "cores": os.cpu_count(), "logical_processors": os.cpu_count(),
            "memory_gb": None, "os": platform.platform()}
    if sys.platform.startswith("win"):
        def query(expression):
            command = ["powershell", "-NoProfile", "-Command", expression]
            return subprocess.run(command, capture_output=True, text=True).stdout.strip()

        name = query("(Get-CimInstance Win32_Processor).Name").replace("(TM)", "").replace("(R)", "")
        memory = float(query("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"))
        info.update(processor=" ".join(name.split()),
                    cores=int(query("(Get-CimInstance Win32_Processor).NumberOfCores")),
                    logical_processors=int(query("(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors")),
                    memory_gb=round(memory / 2 ** 30, 1),
                    os=query("(Get-CimInstance Win32_OperatingSystem).Caption").replace("Microsoft ", "")
                    + " " + platform.version())
    numerical = environment()
    info.update({k: numerical[k] for k in ("python", "numpy", "blas", "blas_kernel", "simd")})
    from importlib.metadata import PackageNotFoundError, version
    for package in ("scipy", "pymoo", "cma", "threadpoolctl"):
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = None
    return info


def measure(problem, method, options, budget, repetitions, stream):
    search(method, CountedProblem(problem, 300), stream(0), options)
    total, inside = [], []
    for r in range(repetitions):
        counted = CountedProblem(problem, budget)
        start = time.perf_counter()
        search(method, counted, stream(r), options)
        total.append(time.perf_counter() - start)
        inside.append(counted.problem_seconds)
    return total, inside


def write(name, rows):
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def time_methods():
    rows = []
    for method, options in {"clonalopt": {}, **chosen_options()}.items():
        repetitions = REPETITIONS if method == "clonalopt" else OTHER_REPETITIONS
        for problem in rwcop.all_problems():
            total, inside = measure(problem, method, options, BUDGET, repetitions,
                                    lambda r: P.run_stream(problem.number, 900 + r, method))
            rows.append({"method": method, "problem": problem.id, "dimension": problem.dimension,
                         "constraints": problem.n_ineq + problem.n_eq, "evaluations": BUDGET, "runs": repetitions,
                         "median_seconds": float(np.median(total)), "smallest_seconds": min(total),
                         "largest_seconds": max(total), "median_problem_seconds": float(np.median(inside))})
        mine = [r["median_seconds"] for r in rows if r["method"] == method]
        print(f"{method}: median over problems {np.median(mine):.3f} s, largest {max(mine):.3f} s", flush=True)
        write("timing.csv", rows)


def time_complexity():
    rows = []
    for problem in rwcop.all_problems():
        total, inside = measure(problem, "clonalopt", {}, COMPLEXITY_BUDGET, 1,
                                lambda r: P.run_stream(problem.number, 900 + r, "clonalopt"))
        rows.append({"problem": problem.id, "evaluations": COMPLEXITY_BUDGET, "problem_seconds": inside[0], "seconds": total[0]})
    print(f"complexity: mean {np.mean([r['seconds'] for r in rows]):.2f} s", flush=True)
    write("timing_complexity.csv", rows)


def time_simulation():
    spec = importlib.util.spec_from_file_location("suspension", EXAMPLES / "suspension.py")
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    rows = []
    for steps in SIMULATION_STEPS:
        problem = example.make_problem(steps)
        total, inside = measure(problem, "clonalopt", {}, SIMULATION_BUDGET, SIMULATION_REPETITIONS,
                                lambda r: np.random.default_rng([P.STUDY_SEED, steps, r]))
        rows.append({"steps": steps, "evaluations": SIMULATION_BUDGET, "runs": SIMULATION_REPETITIONS,
                     "milliseconds_per_evaluation": 1000 * float(np.median(inside)) / SIMULATION_BUDGET,
                     "median_seconds": float(np.median(total)), "median_problem_seconds": float(np.median(inside))})
        print(rows[-1], flush=True)
    write("timing_simulation.csv", rows)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    description = dict(machine(), power_throttling=full_speed())
    (RESULTS / "machine.json").write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8", newline="\n")
    time_methods()
    time_complexity()
    time_simulation()


if __name__ == "__main__":
    sys.exit(main())
