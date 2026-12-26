# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Command line options that several scripts share."""

import argparse
import os
import sys

MOST_WORKERS = 61 if sys.platform.startswith("win") else 10_000
"""Windows cannot wait for more processes at the same time."""


def at_least_one(text):
    """A whole number of at least 1, as the value of an option."""
    try:
        number = int(text)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of at least 1")
    return number


def add_workers(parser):
    """Add the option --workers, the number of runs at the same time. The default is half of the cores."""
    parser.add_argument("--workers", type=lambda text: min(at_least_one(text), MOST_WORKERS), metavar="N",
                        default=min(max(1, (os.cpu_count() or 2) // 2), MOST_WORKERS), help="number of runs at the same time")
