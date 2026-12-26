# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Complete runs through the interface, from the definition of a problem to the exported files.

The three ways to state a problem are compared on the same design problem, the three-bar truss
(RC20): the built-in problem, formulas typed into the page and a Python function in a file.
"""

import csv
import io
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

import rwcop
from rwcop import official_data

from clonalopt import FunctionProblem, Settings, load_problem_file, optimize
from clonalopt.app import server
from clonalopt.examples import EXAMPLES

TRUSS_FILE = '''
import math
from clonalopt import FunctionProblem

def truss(x):
    a1, a2 = x
    d = math.sqrt(2.0) * a1 ** 2 + 2.0 * a1 * a2
    return ((2.0 * math.sqrt(2.0) * a1 + a2) * 100.0,
            [(math.sqrt(2.0) * a1 + a2) / d * 2.0 - 2.0, a2 / d * 2.0 - 2.0,
             1.0 / (math.sqrt(2.0) * a2 + a1) * 2.0 - 2.0])

problem = FunctionProblem("Truss", [("A1", 0.0, 1.0), ("A2", 0.0, 1.0)], truss)
'''


@pytest.fixture(scope="module")
def base():
    instance = server.make_server(0)
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{instance.server_address[1]}"
    instance.shutdown()
    instance.server_close()


@pytest.fixture
def register():
    keys = []

    def add(problem):
        keys.append(server.register_problem(problem, "PY"))
        return keys[-1]

    yield add
    for key in keys:
        del server.EXTRA_PROBLEMS[key]


def call(url, payload=None, headers=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def finish(base, payload, timeout=60.0):
    status, body = call(base + "/api/run", payload)
    assert status == 200, body
    address = f"{base}/api/jobs/{json.loads(body)['id']}"
    end = time.time() + timeout
    while time.time() < end:
        job = json.loads(call(address)[1])
        if job["status"] != "running":
            return job, address
        time.sleep(0.05)
    raise AssertionError("the job did not finish in time")


def exported(address):
    """The JSON record and the rows of the CSV file that the page downloads."""
    record = json.loads(call(address + "/export?format=json")[1])
    return record, list(csv.DictReader(io.StringIO(call(address + "/export?format=csv")[1].decode("utf-8"))))


def test_the_three_entry_routes_give_the_same_design(base, register, tmp_path):
    path = tmp_path / "truss.py"
    path.write_text(TRUSS_FILE, encoding="utf-8")
    (loaded,) = load_problem_file(path)
    routes = {"library": {"kind": "builtin", "key": "RC20"},
              "formulas": {"kind": "custom", "spec": EXAMPLES["three_bar_truss"]},
              "function": {"kind": "python", "key": register(loaded)}}
    runs = {}
    for name, problem in routes.items():
        job, address = finish(base, {"problem": problem, "budget": 5000, "seed": 9})
        assert job["status"] == "done"
        runs[name] = job["results"][0]
        record, (row,) = exported(address)
        for quantity in ("x", "f", "g", "h", "violation", "status", "evaluations"):
            assert record["results"][0][quantity] == runs[name][quantity], quantity
        assert float(row["objective"]) == runs[name]["f"] and row["status"] == "feasible"
    assert {r["status"] for r in runs.values()} == {"feasible"}
    # The routes can round the last digit differently, so equality of every digit is not required.
    for name in ("formulas", "function"):
        assert runs[name]["f"] == pytest.approx(runs["library"]["f"], rel=1e-6)
    assert runs["library"]["f"] == pytest.approx(rwcop.get_problem(20).best_known, rel=1e-4)


def test_an_infeasible_problem_reports_its_smallest_violation(base):
    spec = {"name": "No solution", "objective": "x", "constraints": ["x >= 2"],
            "variables": [{"name": "x", "lower": 0, "upper": 1}]}
    job, address = finish(base, {"problem": {"kind": "custom", "spec": spec}, "budget": 1000, "seed": 1})
    (run,) = job["results"]
    assert job["status"] == "done" and run["status"] == "infeasible" and not run["feasible"]
    assert run["x"][0] == pytest.approx(1.0) and run["violation"] == pytest.approx(1.0)
    _, rows = exported(address)
    assert rows[0]["status"] == "infeasible" and rows[0]["feasible"] == "False"


def test_a_failing_simulation_is_reported_as_failed_in_every_output(base, register):
    key = register(FunctionProblem("Fails", [("x", 0.0, 1.0)], lambda x: (float("nan"), [x[0] - 2.0])))
    job, address = finish(base, {"problem": {"kind": "python", "key": key}, "budget": 400, "runs": 2, "seed": 1})
    assert job["status"] == "done" and job["summary"]["failed"] == 2 and job["summary"]["feasible"] == 0
    for run in job["results"]:
        assert run["status"] == "failed" and not run["feasible"] and run["f"] is None
        assert run["failed_evaluations"] == run["evaluations"] == 400
    record, rows = exported(address)
    assert [r["status"] for r in record["results"]] == ["failed", "failed"]
    assert [r["status"] for r in rows] == ["failed", "failed"] and rows[0]["objective"] == "inf"


def test_an_exception_in_the_user_function_reaches_the_page(base, register):
    def crash(x):
        raise RuntimeError("the solver crashed")

    problem = FunctionProblem("Crash", [("x", 0.0, 1.0)], lambda x: x[0])
    problem.evaluate = crash
    job, _ = finish(base, {"problem": {"kind": "python", "key": register(problem)}, "budget": 100, "seed": 1})
    assert job["status"] == "error" and "the solver crashed" in job["error"] and job["results"] == []


def test_an_error_in_the_output_function_does_not_lose_the_run(base, register):
    def outputs(x):
        raise ValueError("no such quantity")

    problem = FunctionProblem("Outputs", [("x", 0.0, 1.0)], lambda x: x[0], outputs=outputs)
    job, address = finish(base, {"problem": {"kind": "python", "key": register(problem)}, "budget": 300, "seed": 1})
    (run,) = job["results"]
    assert job["status"] == "done" and run["status"] == "feasible" and run["evaluations"] == 300
    assert run["derived_error"] == "ValueError: no such quantity" and "derived" not in run
    assert exported(address)[0]["results"][0]["derived_error"] == run["derived_error"]


@pytest.mark.parametrize("change", [
    {"objective": "A1 +"},
    {"objective": "__import__('os')"},
    {"constraints": ["A1 + A2"]},
    {"variables": [{"name": "A1", "lower": 1, "upper": 0}]},
])
def test_invalid_formulas_are_refused_before_a_run_starts(base, change):
    spec = dict(EXAMPLES["three_bar_truss"], **change)
    checked = json.loads(call(base + "/api/check", {"spec": spec})[1])
    assert checked["ok"] is False and checked["error"]
    status, body = call(base + "/api/run", {"problem": {"kind": "custom", "spec": spec}, "budget": 100})
    assert status == 400 and json.loads(body)["error"] == checked["error"]


def test_a_stopped_run_keeps_a_valid_partial_result(base):
    _, body = call(base + "/api/run", {"problem": {"kind": "builtin", "key": "RC19"},
                                       "budget": 2_000_000, "runs": 3, "seed": 1})
    address = f"{base}/api/jobs/{json.loads(body)['id']}"
    end = time.time() + 30
    while time.time() < end:
        current = json.loads(call(address)[1])["current"]
        if current and current["evaluations"] > 1000:
            break
        time.sleep(0.02)
    call(address + "/stop", {})
    while time.time() < end:
        job = json.loads(call(address)[1])
        if job["status"] != "running":
            break
        time.sleep(0.02)
    assert job["status"] == "stopped" and job["runs_done"] == 1
    (run,) = job["results"]
    assert run["stopped"] == "stop requested" and 1000 < run["evaluations"] < 2_000_000
    problem = rwcop.get_problem(19)
    again = problem.evaluate(np.array(run["x"]))
    assert float(again.f) == run["f"] and sum(run["evaluations_by_purpose"].values()) == run["evaluations"]
    record, (row,) = exported(address)
    for quantity in ("x", "f", "violation", "status", "evaluations", "stopped"):
        assert record["results"][0][quantity] == run[quantity], quantity
    assert float(row["objective"]) == run["f"] and int(row["evaluations"]) == run["evaluations"]


def test_the_exported_record_repeats_the_run(base):
    chosen = {"population": 12, "decay": 2.0, "repair_steps": 3}
    job, address = finish(base, {"problem": {"kind": "builtin", "key": "RC17"}, "budget": 3000, "runs": 2,
                                 "settings": chosen})
    record, _ = exported(address)
    assert {name: record["settings"][name] for name in chosen} == chosen
    assert set(record["environment"]) >= {"python", "numpy", "system", "machine", "blas", "blas_kernel", "simd"}
    for run in record["results"]:
        again = optimize(rwcop.get_problem(record["problem"]["id"]), record["budget"],
                         Settings(**record["settings"]), run["seed"]).to_dict()
        for name in ("x", "f", "g", "h", "violation", "status", "evaluations_by_purpose", "history"):
            assert again[name] == run[name], name


def test_missing_data_tables_are_announced_and_explained(base, monkeypatch, tmp_path):
    monkeypatch.setenv("RWCOP_DATA_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(official_data, "SOURCES", (("http://127.0.0.1:9/SOFTWARE.zip", {}),))
    monkeypatch.setattr(official_data, "TIMEOUT", 2.0)
    from rwcop import core
    core.load_data.cache_clear()
    try:
        catalog = json.loads(call(base + "/api/problems")[1])
        assert catalog["tables_installed"] is False
        assert sum(p["needs_tables"] for p in catalog["problems"]) == 17
        job, _ = finish(base, {"problem": {"kind": "builtin", "key": "RC34"}, "budget": 100, "seed": 1})
        assert job["status"] == "error" and "--from-zip" in job["error"]
        job, _ = finish(base, {"problem": {"kind": "builtin", "key": "RC20"}, "budget": 100, "seed": 1})
        assert job["status"] == "done"                      # the other problems are not affected
    finally:
        core.load_data.cache_clear()


@pytest.mark.parametrize("headers", [{"Origin": "http://example.org"}, {"Host": "example.org"}])
def test_requests_of_other_web_sites_are_refused(base, headers):
    assert call(base + "/api/problems", headers=headers)[0] == 403
    assert call(base + "/api/run", {"problem": {"kind": "builtin", "key": "RC20"}}, headers)[0] == 403


def test_the_page_may_use_either_name_of_this_computer(base):
    port = base.rsplit(":", 1)[1]
    assert call(base + "/api/problems", headers={"Host": f"localhost:{port}"})[0] == 200
    assert call(base + "/api/problems", headers={"Origin": base})[0] == 200
