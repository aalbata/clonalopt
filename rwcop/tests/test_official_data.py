# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Download-on-first-use of the official data tables, tested with a synthetic SOFTWARE.zip."""

import hashlib
import http.client
import io
import zipfile

import pytest

from rwcop import official_data as od


def make_zip(tables):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in tables.items():
            archive.writestr(od.ZIP_FOLDER + name, data)
    return buffer.getvalue()


@pytest.fixture
def synthetic_suite(monkeypatch, tmp_path):
    """A SOFTWARE.zip with small tables, the checksums that match it and an empty data folder."""
    tables = {name: f"{i} 1.5 -2\n3 4 5\n".encode() for i, name in enumerate(od.TABLES)}
    content = make_zip(tables)
    monkeypatch.setattr(od, "TABLES", {name: hashlib.sha256(data).hexdigest() for name, data in tables.items()})
    monkeypatch.setattr(od, "ZIP_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setenv("RWCOP_DATA_DIR", str(tmp_path / "tables"))
    path = tmp_path / "SOFTWARE.zip"
    path.write_bytes(content)
    return path, tables


def test_folder_follows_the_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("RWCOP_DATA_DIR", str(tmp_path))
    assert od.data_folder() == tmp_path


def test_install_from_a_local_copy(synthetic_suite, monkeypatch):
    path, tables = synthetic_suite
    folder = od.install_from_zip(path)
    for name, data in tables.items():
        assert (folder / name).read_bytes() == data

    def no_download(*_):
        raise AssertionError("complete tables must not be downloaded again")

    monkeypatch.setattr(od, "_download", no_download)
    assert od.ensure_tables() == folder
    assert od.table_path(next(iter(tables))).parent == folder


def test_a_different_zip_is_rejected(synthetic_suite, tmp_path):
    other = tmp_path / "other.zip"
    other.write_bytes(make_zip({"x.txt": b"1"}))
    with pytest.raises(od.DataUnavailable, match="other.zip is damaged or not the expected file. Download SOFTWARE.zip again"):
        od.install_from_zip(other)
    assert not od.data_folder().exists()


def test_a_damaged_table_is_replaced(synthetic_suite, monkeypatch):
    path, tables = synthetic_suite
    folder = od.install_from_zip(path)
    name = next(iter(tables))
    (folder / name).write_bytes(b"damaged")
    monkeypatch.setattr(od, "_download", lambda *_: path.read_bytes())
    assert od.ensure_tables() == folder
    assert (folder / name).read_bytes() == tables[name]


def test_a_failed_download_explains_the_offline_route(synthetic_suite, monkeypatch):
    monkeypatch.setattr(od, "SOURCES", (("http://127.0.0.1:9/SOFTWARE.zip", {}),))
    monkeypatch.setattr(od, "TIMEOUT", 2.0)
    with pytest.raises(od.DataUnavailable, match="--from-zip"):
        od.ensure_tables()


def test_unknown_table_name():
    with pytest.raises(KeyError):
        od.table_path("unknown.txt")


def test_the_next_address_is_tried_when_one_fails(synthetic_suite, monkeypatch):
    """The archive copy is used when the repository no longer delivers the file."""
    path, tables = synthetic_suite
    asked = []

    class Response(io.BytesIO):
        pass

    def urlopen(request, timeout):
        asked.append(request.full_url)
        if len(asked) == 1:
            raise OSError("not found")
        return Response(b"another file" if len(asked) == 2 else path.read_bytes())

    monkeypatch.setattr(od.urllib.request, "urlopen", urlopen)
    assert not od.tables_installed()
    od.ensure_tables()
    assert od.tables_installed() and asked == [url for url, _ in od.SOURCES]
    assert asked[-1] == od.ARCHIVE_URL


def test_the_next_address_is_tried_when_a_download_breaks_off(synthetic_suite, monkeypatch):
    path, _ = synthetic_suite
    asked = []

    class Broken(io.BytesIO):
        def read(self, *_):
            raise http.client.IncompleteRead(b"half", 100)

    def urlopen(request, timeout):
        asked.append(request.full_url)
        return Broken() if len(asked) == 1 else io.BytesIO(path.read_bytes())

    monkeypatch.setattr(od.urllib.request, "urlopen", urlopen)
    od.ensure_tables()
    assert od.tables_installed() and len(asked) == 2


def test_a_download_can_be_stopped_between_the_addresses(synthetic_suite, monkeypatch):
    asked = []

    def urlopen(request, timeout):
        asked.append(request.full_url)
        raise OSError("no answer")

    monkeypatch.setattr(od.urllib.request, "urlopen", urlopen)
    with pytest.raises(od.DataUnavailable, match="was stopped"):
        od.ensure_tables(lambda: len(asked) == 1)
    assert len(asked) == 1 and not od.tables_installed()


def test_the_folder_is_printed_to_an_output_that_cannot_hold_its_name(monkeypatch, tmp_path):
    folder = tmp_path / "\u03a9"
    monkeypatch.setenv("RWCOP_DATA_DIR", str(folder))
    raw = io.BytesIO()
    monkeypatch.setattr(od.sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    assert od.main(["--where"]) == 0
    od.sys.stdout.flush()
    assert b"\\u03a9" in raw.getvalue()


def test_only_the_listed_problems_use_the_tables(monkeypatch):
    import rwcop
    from rwcop import core

    try:
        od.ensure_tables()
    except od.DataUnavailable as exc:
        pytest.skip(f"official data tables unavailable: {exc}")
    users = []
    for p in rwcop.all_problems():
        core.load_data.cache_clear()
        p.evaluate((p.lower + p.upper) / 2)
        if core.load_data.cache_info().currsize:
            users.append(p.number)
    assert tuple(users) == od.PROBLEMS_WITH_TABLES and len(users) == 17
