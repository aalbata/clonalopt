# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The user guide describes the exported columns, the settings and the options of the code, and the README
of the study describes every column of the stored results."""

import csv
import dataclasses
import io
import re
from pathlib import Path

import pytest

from clonalopt import Result, Settings
from clonalopt.app import server

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "user_guide.md"
STUDY = Path(__file__).resolve().parents[1] / "evaluation"


def finished_job():
    problem, kind, key = server.build_problem({"kind": "builtin", "number": 20})
    job = server.Job(problem, kind, key, Settings(), 500, [7, 8])
    job.run()
    assert job.status == "done"
    return job


def header(body):
    return next(csv.reader(io.StringIO(body.decode("utf-8"))))


def test_guide_lists_the_exported_columns():
    text = GUIDE.read_text(encoding="utf-8")
    job = finished_job()
    runs = header(job.export("csv")[0])
    fixed = runs[:len(runs) - len(job.description["variables"]) - len(job.description["constraint_labels"])]
    assert fixed == ["run", "seed", "status", "feasible", "objective", "mean_violation", "evaluations",
                     "failed_evaluations", "seconds", "evaluation_seconds"]
    for column in fixed:
        assert f"| `{column}` |" in text, column
    history = header(job.export("history")[0])
    for column in history:
        assert f"`{column}`" in text, column


def test_guide_lists_every_field_of_a_result():
    text = GUIDE.read_text(encoding="utf-8")
    fields = {f.name for f in dataclasses.fields(Result)} | {"status"}
    for name in fields:
        assert f"`{name}`" in text, name


def blocks_of_section(number):
    """The Python examples in a section of the guide."""
    section = re.search(rf"^## {number}\. .*?(?=^## |\Z)", GUIDE.read_text(encoding="utf-8"), re.M | re.S).group(0)
    return re.findall(r"```python\n(.*?)```", section, re.S)


def test_the_example_for_a_downloaded_problem_repeats_the_run(monkeypatch, tmp_path):
    problem, kind, key = server.build_problem({"kind": "custom", "spec": server.EXAMPLES["spring"]})
    job = server.Job(problem, kind, key, Settings(population=10), 800, [5])
    job.run()
    body, _, name = job.export("json")
    (tmp_path / name).write_bytes(body)
    (code,) = blocks_of_section(7)
    named = re.search(r'open\("([^"]+)"', code).group(1)
    monkeypatch.chdir(tmp_path)
    scope = {}
    exec(compile(code.replace(named, name), "guide", "exec"), scope)
    assert scope["result"].x.tolist() == job.results[0]["x"] and scope["result"].f == job.results[0]["f"]


def test_guide_lists_every_setting_with_its_default():
    text = GUIDE.read_text(encoding="utf-8")
    for field in dataclasses.fields(Settings):
        default = field.default
        shown = f'`"{default}"`' if isinstance(default, str) else f"`{default}`" if isinstance(default, bool) else f"{default:g}"
        assert f"| `{field.name}` | {shown} |" in text, field.name


def test_guide_lists_the_command_line_options(monkeypatch):
    text = GUIDE.read_text(encoding="utf-8")
    for option in ("--port", "--no-browser", "--problems"):
        assert f"`{option}" in text, option
    tried = []

    def busy(address, handler):
        tried.append(address[1])
        raise OSError("in use")
    monkeypatch.setattr(server, "Server", busy)
    with pytest.raises(OSError):
        server.make_server(9000)
    assert tried == list(range(9000, 9020)) and "the next 19 ports" in text


def test_readme_of_the_study_defines_every_column_of_the_results():
    text = (STUDY / "README.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`([^`\n]+)`", text))
    patterns = [(end, f"ALGORITHM{end}") for end in ("_feasible_runs", "_median_gap", "_runs_below")]
    files = sorted((STUDY / "results").glob("*.csv"))
    if not files:
        pytest.skip("no stored results in evaluation/results")
    for path in files:
        environment = path.name.startswith("runs_environment_") and "runs_environment_NAME.csv" in named
        assert path.name in named or environment, path.name
        with open(path, newline="", encoding="utf-8") as fh:
            columns = next(csv.reader(fh))
        for column in columns:
            shown = {column, re.sub(r"^(feasible|score), .+", r"\1, GROUP", column)}
            if path.name == "competition_problems.csv":
                shown |= {pattern for end, pattern in patterns if column.endswith(end)}
            assert shown & named, f"{path.name}: {column}"
