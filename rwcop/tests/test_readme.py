# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The examples in the README run as they are printed, one after the other."""

import re
from pathlib import Path

import pytest

import rwcop

README = Path(__file__).resolve().parents[1] / "README.md"


def test_examples(capsys):
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL)
    assert len(blocks) == 2
    names = {}
    for block in blocks:
        exec(block, names)
    problem, counted = names["problem"], names["counted"]
    assert problem.id == "RC19" and counted.used == 1
    assert counted.best_f == float(names["e"].f) and counted.best_violation > 0.0
    assert len(capsys.readouterr().out.strip().splitlines()) >= 3
    # After the budget is used, a further call raises the error that the README names
    counted.evaluate([names["x"]] * 999)
    with pytest.raises(rwcop.BudgetExhausted):
        counted.evaluate(names["x"])
