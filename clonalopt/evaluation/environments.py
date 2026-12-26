# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Repeats the runs of the released settings in changed numerical environments.

The same seeds, settings and code are run with other versions of the elementary operations, which
round some results differently in the last digit:

    numpy-kernels    NumPy without its kernels for newer processors (AVX2 and FMA instructions)
    blas-kernel      OpenBLAS with the kernel for an older processor
    math-library     the mathematical functions of the Windows C library without FMA instructions
    all-changed      the three changes together

Each environment repeats the RUNS runs of all problems with 10,000 evaluations and writes
results/runs_environment_<name>.csv. ``evaluation.summarize`` compares them with runs_released.csv.
Three more files come from other installations. runs_environment_older-packages.csv was made on the
computer of the study with the lowest versions that the packages allow (Python 3.10.11 and
NumPy 1.24.0). runs_environment_linux.csv was made under Linux (Debian 13.8, Python 3.13.5,
NumPy 2.5.2) on two identical emulated computers with an Intel Haswell processor, which ran on the
computer of the study. runs_environment_other-computer.csv holds the runs of the same settings on another
computer (Intel Core Ultra 7 155U, Windows 11 Enterprise, Python 3.12.10, NumPy 2.5.2). These were
made before the rule for values that are not finite was introduced, which matters only for runs
that met such values (column ``failed`` of runs_released.csv).

Usage, from the clonalopt folder:
    python -m evaluation.environments --workers 10
        the four changed environments (the change of the math library works on Windows only)
    python -m evaluation.environments --record NAME --workers 10
        repeats the runs with the computer, Python and packages of this command and writes them to
        results/runs_environment_NAME.csv, so that ``evaluation.summarize`` compares them as well
"""

import argparse
import os
import subprocess
import sys

from .options import add_workers

ENVIRONMENTS = {
    "numpy-kernels": ("numpy",),
    "blas-kernel": ("blas",),
    "math-library": ("math",),
    "all-changed": ("numpy", "blas", "math"),
}
SWITCH = "EVALUATION_WITHOUT_FMA3"


def variables(changes):
    """Environment variables that must be set before a process loads NumPy."""
    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__

    out = {}
    if "numpy" in changes:
        out["NPY_DISABLE_CPU_FEATURES"] = " ".join(name for name in __cpu_dispatch__ if __cpu_features__.get(name))
    if "blas" in changes:
        out["OPENBLAS_CORETYPE"] = "Nehalem"
    if "math" in changes:
        out[SWITCH] = "1"
    return out


def apply_math_switch():
    """Called in every process of ``evaluation.runner``; does nothing unless SWITCH is set."""
    if os.environ.get(SWITCH) == "1":
        import ctypes

        ctypes.CDLL("ucrtbase")._set_FMA3_enable(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_workers(ap)
    ap.add_argument("--record", metavar="NAME", help="repeat the runs as they are here and store them under this name")
    args = ap.parse_args(argv)
    if args.record:
        from . import protocol as P
        from .runner import run_tasks
        from .study import tasks

        entries = [("released", "clonalopt", {})]
        run_tasks(f"environment_{args.record}", tasks(entries, levels=P.LEVELS[:2]), args.workers)
        return 0
    for name, changes in ENVIRONMENTS.items():
        command = [sys.executable, "-m", "evaluation.environments", "--record", name, "--workers", str(args.workers)]
        subprocess.run(command, env={**os.environ, **variables(changes)}, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
