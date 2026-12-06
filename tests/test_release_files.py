# Verify exact release bytes before replacing local data or recording a new revision.

import hashlib
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from rogernet.acquisition import budget, inventory, plan, release_files


@pytest.mark.parametrize("format", ["blob", "sha256"])
def test_pinned_download_is_atomic_repeatable_and_budgeted(tmp_path, monkeypatch, format):
    data = b"court,score\n"
    if format == "blob":
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
    else:
        digest = hashlib.sha256(data)
    source = {
        "repo_id": "owner/release",
        "revision": "abc123",
        "local_dir": "raw",
        "files": {"match.csv": {"size": len(data), format: digest.hexdigest()}},
    }
    monkeypatch.setattr(release_files, "project_root", lambda: tmp_path)
    monkeypatch.setattr(plan, "inventory_dir", lambda: tmp_path)
    monkeypatch.setattr(inventory, "inventory_dir", lambda: tmp_path)
    monkeypatch.setattr(inventory, "project_root", lambda: tmp_path)
    received = bytearray(b"bad contents")
    calls = []

    def get(url, **_):
        calls.append(url)
        return nullcontext(
            SimpleNamespace(
                raise_for_status=lambda: None,
                iter_content=lambda size: (bytes(received),),
            )
        )

    monkeypatch.setattr(release_files.requests, "get", get)
    dest = tmp_path / "raw/match.csv"
    dest.parent.mkdir()
    dest.write_text("keep old version")
    with pytest.raises(RuntimeError, match="budget"):
        release_files.fetch("tennis", source, budget_gb=1e-9, dry_run=False)
    assert calls == []
    with pytest.raises(ValueError, match="pinned"):
        release_files.fetch("tennis", source, budget_gb=1, dry_run=False)
    assert dest.read_text() == "keep old version"
    assert inventory.load() == {}
    received[:] = data
    release_files.fetch("tennis", source, budget_gb=1, dry_run=False)
    release_files.fetch("tennis", source, budget_gb=1, dry_run=False)
    assert len(calls) == 2
    record = inventory.load()["raw/match.csv"]
    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["revision"] == "abc123"
    assert budget.check(0).used == len(data)
