# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
import os
import sys
from pathlib import Path

os.environ["no_proxy"] = ",".join(filter(None, [os.environ.get("no_proxy"), "127.0.0.1"]))
"""The tests talk to their own server, which a proxy of the network cannot reach."""

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / "rwcop" / "src", _ROOT / "clonalopt" / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
