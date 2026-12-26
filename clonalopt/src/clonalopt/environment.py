# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The numerical environment of a run, stored with the exported results.

Two runs with the same seed, settings, problem and budget agree exactly when they are made in the
same environment. Another processor, operating system or NumPy build can round the last digit of
an operation differently. The search compares designs, so one such difference can change which
design is kept and with it the rest of the run. Records from different environments should be
compared through feasibility and objective values.
"""

from __future__ import annotations

import platform

import numpy as np
from threadpoolctl import threadpool_info

__all__ = ["environment"]


def environment() -> dict:
    """Python, NumPy, linear algebra library with the kernel in use, operating system and processor."""
    record = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": f"{platform.system()} {platform.release()}".strip(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "blas": "",
        "blas_kernel": next((lib.get("architecture") or "" for lib in threadpool_info() if lib["user_api"] == "blas"), ""),
        "simd": [],
    }
    try:
        config = np.show_config(mode="dicts")
    except TypeError:  # NumPy before 1.25 only prints its configuration
        return record
    blas = config.get("Build Dependencies", {}).get("blas", {})
    record["blas"] = " ".join(str(blas.get(k, "")) for k in ("name", "version")).strip()
    record["simd"] = list(config.get("SIMD Extensions", {}).get("found", []))
    return record
