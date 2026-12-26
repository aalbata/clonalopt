# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Data tables of the official code of the suite, downloaded on first use.

Seventeen problems (RC34 to RC43 and RC51 to RC57) use numeric tables that are distributed with the
official MATLAB code of the suite in the organizers' repository
https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation. That repository states no
license, so rwcop does not redistribute the tables. The first time one of these problems is
evaluated, rwcop downloads the file SOFTWARE.zip (42,941 bytes) of a fixed commit of that
repository, checks its SHA-256 checksum and the checksum of each table, and stores the 15 tables
in a folder on the user's computer. Nothing is uploaded, and nothing else is downloaded.

Later changes of the repository have no effect, because the commit is fixed and a file with
another checksum is refused. If the repository is removed, the file is still available from
Software Heritage, a public archive of source code that holds the same commit. rwcop asks the
archive when GitHub does not deliver the file. The other 40 problems never need the tables.

The folder is given by the environment variable RWCOP_DATA_DIR. Without it, the tables are kept in
the folder rwcop of the user's cache folder: %LOCALAPPDATA% on Windows, ~/Library/Caches on macOS,
and $XDG_CACHE_HOME or ~/.cache elsewhere.

Command line:
    python -m rwcop.official_data                    download the tables now and print the folder
    python -m rwcop.official_data --from-zip FILE    take the tables from a copy of SOFTWARE.zip,
                                                     for example on a computer without internet
    python -m rwcop.official_data --where            print the folder only
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import os
import sys
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional, Sequence

__all__ = ["DataUnavailable", "PROBLEMS_WITH_TABLES", "TABLES", "data_folder", "ensure_tables",
           "install_from_zip", "table_path", "tables_installed"]

PROBLEMS_WITH_TABLES = (*range(34, 44), *range(51, 58))
"""Numbers of the problems that use the official tables."""

REPOSITORY = "P-N-Suganthan/2020-RW-Constrained-Optimisation"
COMMIT = "a148874a233f9fb8fa82fdae3b5739d1bba7020d"
"""Commit of the organizers' repository (11 May 2025) from which SOFTWARE.zip is taken."""

ZIP_NAME = "SOFTWARE.zip"
ZIP_SHA256 = "ad5f679d6cf46e690fce27f0e5cd79fdceb3aa4323948adb1b65e4863ed9b825"
ZIP_FOLDER = "Software/CEC2020/input data/"
"""Folder of the tables inside SOFTWARE.zip."""
ARCHIVE_URL = ("https://archive.softwareheritage.org/api/1/content/"
               "sha1_git:405aa1476ff0a0014a114c6ea0e0316d09b6edf3/raw/")
"""The same file in the Software Heritage archive, addressed by its content."""

SOURCES = (
    (f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{ZIP_NAME}", {}),
    (f"https://api.github.com/repos/{REPOSITORY}/contents/{ZIP_NAME}?ref={COMMIT}",
     {"Accept": "application/vnd.github.raw"}),
    (ARCHIVE_URL, {}),
)
"""Addresses tried in turn, with their request headers."""

TABLES = {
    "FunctionPS11_B.txt": "7bb591372f2fefd2396cbb6d02562faf5d3935e18edbd147fded6a8681bbd1d6",
    "FunctionPS11_G.txt": "b84e5776997dc248fe90e39c04124591f9ae8a26c5c8a4c747cdb288ec9793b4",
    "FunctionPS11_P.txt": "ff2381360faeaa258dad7f473b1bf4ff24891740e2cd982f3a4dcd0ee3f01e9a",
    "FunctionPS11_Q.txt": "a74e4de23496323453757df2eff0dcccd6740e5ea2d760acd0f87200ee624abf",
    "FunctionPS14_linedata.txt": "a12b6e134acf79778775633b0344570f2fb11b2012dfbccf53672a836f87b58d",
    "FunctionPS1_B.txt": "3349b51cb1660636fe2e4470a417f327d4fc6883e1b29f72b7fdf1403cabcf8f",
    "FunctionPS1_G.txt": "c2e8b4d98d5dece82e5f93a74f86078d368ec5dcbab1bfb064990956fd0ba0ab",
    "FunctionPS1_P.txt": "4b3f5cf55799085659e0c59da0f15058ebce8635e63b6ea59cf03184ca4845ec",
    "FunctionPS1_Q.txt": "6015bb8ef4d175b2c4c55883122c7ad541314289838f92605afaf886dec90969",
    "FunctionPS2_B.txt": "ea2b68673ac374b3999f40b46f29cd426c0b0b085c1ab0736333341cee47b295",
    "FunctionPS2_G.txt": "c591a7d5a7f29263eb53021a05e90a64c099c45c57e8629d57a68f89b179dceb",
    "FunctionPS2_P.txt": "9ba17be3d481ba87f7ff5813e5a029ac350d0150aff7205e27fcf8d02e54ef2e",
    "FunctionPS2_Q.txt": "e9d990d7778d0fa5fbeb9821ab1f6739280aa52d73510757239fd0ccb58f6419",
    "FunctionRM_dairy.txt": "bdc8f9c7ac8227758aedce764335ce272286ad72230222a036e999a13e624df1",
    "FunctionRM_feed.txt": "47f93abacf733941b54e098e76327a3c52b651f503ca39b8cb8cbdb32a96e6bd",
}
"""SHA-256 checksum of each table, as contained in SOFTWARE.zip of the commit above."""

TIMEOUT = 10.0
"""Seconds to wait for the connection to each download address and for each part of the file."""

_lock = threading.Lock()


class DataUnavailable(RuntimeError):
    """The official data tables are missing and could not be obtained."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def data_folder() -> Path:
    """Folder that holds the official tables."""
    configured = os.environ.get("RWCOP_DATA_DIR")
    if configured:
        return Path(configured).expanduser()
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "rwcop" / f"official-{COMMIT[:7]}"


def _complete(folder: Path) -> bool:
    for name, digest in TABLES.items():
        path = folder / name
        if not path.is_file() or _sha256(path.read_bytes()) != digest:
            return False
    return True


def _install(content: bytes, folder: Path, source: str) -> None:
    """Check SOFTWARE.zip and write its tables into ``folder``."""
    if _sha256(content) != ZIP_SHA256:
        raise DataUnavailable(f"{source} is damaged or not the expected file. Download {ZIP_NAME} again from "
                              f"https://github.com/{REPOSITORY} (commit {COMMIT[:7]}) or {ARCHIVE_URL}")
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for name, digest in TABLES.items():
            data = archive.read(ZIP_FOLDER + name)
            if _sha256(data) != digest:
                raise DataUnavailable(f"{name} in {source} does not have the expected checksum")
            handle, temporary = tempfile.mkstemp(dir=folder, prefix=name, suffix=".part")
            with os.fdopen(handle, "wb") as fh:
                fh.write(data)
            os.replace(temporary, folder / name)


def _download(should_stop=None) -> bytes:
    reasons = []
    for url, headers in SOURCES:
        if should_stop is not None and should_stop():
            raise DataUnavailable("the download of the official data tables was stopped")
        request = urllib.request.Request(url, headers={"User-Agent": "rwcop", **headers})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                content = response.read()
        except (OSError, http.client.HTTPException) as exc:
            reasons.append(f"{url}: {exc}")
            continue
        if _sha256(content) == ZIP_SHA256:
            return content
        reasons.append(f"{url}: unexpected checksum")
    raise DataUnavailable(
        "The data tables of RC34 to RC43 and RC51 to RC57 come from the official code of the suite "
        f"and are downloaded on first use, but the download failed ({'; '.join(reasons)}). Connect "
        f"to the internet and try again, or download {ZIP_NAME} from https://github.com/{REPOSITORY} "
        f"(commit {COMMIT[:7]}) or {ARCHIVE_URL} and run: "
        f"python -m rwcop.official_data --from-zip {ZIP_NAME}. The other 40 problems do not need "
        "the tables")


def tables_installed() -> bool:
    """True when all official tables are on this computer with the expected checksums."""
    return _complete(data_folder())


def ensure_tables(should_stop=None) -> Path:
    """Folder with all official tables, downloading them first when they are missing. The function
    ``should_stop`` is asked before each download address, and True ends the download."""
    folder = data_folder()
    if _complete(folder):
        return folder
    with _lock:
        if not _complete(folder):
            _install(_download(should_stop), folder, ZIP_NAME)
    return folder


def install_from_zip(path) -> Path:
    """Write the tables from a local copy of SOFTWARE.zip and return their folder."""
    path = Path(path)
    folder = data_folder()
    with _lock:
        _install(path.read_bytes(), folder, str(path))
    return folder


def table_path(name: str) -> Path:
    """Path of one official table, downloading the tables first when they are missing."""
    if name not in TABLES:
        raise KeyError(f"{name} is not one of the official data tables")
    return ensure_tables() / name


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rwcop.official_data",
                                     description="Obtain the official data tables of the suite.")
    parser.add_argument("--from-zip", metavar="FILE", help="take the tables from a copy of SOFTWARE.zip")
    parser.add_argument("--where", action="store_true", help="print the folder of the tables and stop")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # a folder with a letter that a redirected output cannot hold
        sys.stdout.reconfigure(errors="backslashreplace")
    if args.where:
        print(data_folder())
        return 0
    try:
        folder = install_from_zip(args.from_zip) if args.from_zip else ensure_tables()
    except (DataUnavailable, OSError, KeyError, zipfile.BadZipFile) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"The {len(TABLES)} official tables are in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
