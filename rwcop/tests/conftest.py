# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATA_PROBLEMS = [f"RC{k:02d}" for k in [*range(34, 44), *range(51, 58)]]
"""Problems that use the official data tables (rwcop.official_data)."""


def pytest_collection_modifyitems(config, items):
    """Skip the tests of the 17 problems with official data tables when the tables cannot be
    obtained, for example without internet access; the reason is shown with ``pytest -rs``."""
    needing = [item for item in items if any(f"[{label}]" in item.nodeid for label in DATA_PROBLEMS)]
    if not needing:
        return
    from rwcop.official_data import DataUnavailable, ensure_tables

    try:
        ensure_tables()
    except DataUnavailable as exc:
        marker = pytest.mark.skip(reason=f"official data tables unavailable: {exc}")
        for item in needing:
            item.add_marker(marker)
