# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The result of a run does not depend on the number of threads of the linear algebra library."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from clonalopt.algorithm import one_thread

RUN = """
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_info

from clonalopt import FunctionProblem, optimize
from clonalopt.algorithm import one_thread

rng = np.random.default_rng(3)
a, b = rng.standard_normal((90, 110)), rng.standard_normal(90)

def function(x):
    # Sums of products without the linear algebra library, whose threads are not limited here.
    h = (x[:, None, :] * a).sum(axis=2) - b
    return (x * x).sum(axis=1), np.empty((len(x), 0)), h

def run(seed):
    problem = FunctionProblem("Balances", [(f"x{i}", -5.0, 5.0) for i in range(110)], function, vectorized=True)
    return repr(optimize(problem, budget=700, seed=seed).x.tolist())

one_by_one = [run(seed) for seed in range(3)]
with ThreadPoolExecutor(3) as pool:
    together = list(pool.map(run, range(3)))
with one_thread():
    inside = {lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"}
print(one_by_one)
print("same in several Python threads:", together == one_by_one, "threads inside:", inside or {1})
"""


def run(threads):
    root = Path(__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    env["PYTHONPATH"] = os.pathsep.join([str(root / "clonalopt" / "src"), str(root / "rwcop" / "src"),
                                         env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"] = str(threads)
    return subprocess.run([sys.executable, "-c", RUN], env=env, capture_output=True, text=True, check=True).stdout


def test_result_does_not_depend_on_the_number_of_threads():
    one = run(1)
    assert one.strip().endswith("same in several Python threads: True threads inside: {1}")
    assert run(4) == one


def test_python_threads_use_the_library_one_after_the_other():
    entered, order = threading.Event(), []

    def first():
        with one_thread():
            entered.set()
            time.sleep(0.3)
            order.append("the first has finished")

    def second():
        entered.wait()
        with one_thread():
            order.append("the second starts")

    workers = [threading.Thread(target=target) for target in (first, second)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert order == ["the first has finished", "the second starts"]
