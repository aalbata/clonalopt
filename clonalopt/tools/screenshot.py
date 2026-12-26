# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Screenshot of the browser interface after a finished run, for the documentation.

The script starts the interface on a free port, runs RUNS runs of the welded beam design problem
(RC19) with BUDGET evaluations each, saves the complete result record, and asks Microsoft Edge or
Google Chrome in headless mode to open the page of that run (``/?job=<id>``) and save a PNG.

Usage, from the clonalopt folder:
    python tools/screenshot.py OUTPUT_FOLDER
Writes OUTPUT_FOLDER/interface.png and OUTPUT_FOLDER/interface_run.json.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "rwcop" / "src")]

from clonalopt.app.server import STORE, make_server  # noqa: E402

PROBLEM = "RC19"
BUDGET = 10_000
RUNS = 5
SEED = 1
WINDOW = (1040, 824)
SCALE = 2
BROWSERS = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "msedge", "google-chrome", "chromium", "chrome")


def find_browser():
    for name in BROWSERS:
        path = shutil.which(name) or (name if Path(name).is_file() else None)
        if path:
            return path
    raise SystemExit("no Edge or Chrome executable found")


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    server = make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    payload = {"problem": {"kind": "builtin", "key": PROBLEM}, "budget": BUDGET, "runs": RUNS, "seed": SEED}
    request = urllib.request.Request(base + "/api/run", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=30) as res:
        job_id = json.loads(res.read())["id"]
    job = STORE.get(job_id)
    while job.status == "running":
        time.sleep(0.1)
    if job.status != "done":
        raise SystemExit(f"the run ended with status {job.status}: {job.error}")
    body, _, _ = job.export("json")
    (out / "interface_run.json").write_bytes(body)
    target = (out / "interface.png").resolve()
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--no-first-run", "--no-default-browser-check", f"--user-data-dir={profile}",
                        f"--window-size={WINDOW[0]},{WINDOW[1]}", f"--force-device-scale-factor={SCALE}",
                        "--virtual-time-budget=8000", f"--screenshot={target}",
                        f"{base}/?job={job_id}"], check=True, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if not target.is_file():
        raise SystemExit(f"the browser wrote no screenshot to {target}")
    server.shutdown()
    print(f"wrote {target} and {out / 'interface_run.json'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
