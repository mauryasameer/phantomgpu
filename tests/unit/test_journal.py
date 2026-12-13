import multiprocessing
import os
import stat
import subprocess
import sys
from multiprocessing.synchronize import Event
from pathlib import Path

import pytest

from phantomgpu.journal import Journal, JournalEntry


@pytest.fixture
def dead_pid() -> int:
    with subprocess.Popen([sys.executable, "-c", "pass"]) as process:
        assert process.wait(timeout=10) == 0
        return process.pid


def _add_entries(path: Path, worker: int, start: Event) -> None:
    journal = Journal(path)
    if not start.wait(timeout=15):
        raise TimeoutError("journal writers did not start")
    for index in range(25):
        request_id = f"{worker}-{index}"
        journal.add(JournalEntry(request_id, "T4", 1.0, os.getpid(), name=f"runtimes/{request_id}"))


def test_add_update_remove_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "runtimes.json"
    journal = Journal(path)
    entry = JournalEntry("request-1", "T4", 1.0, os.getpid())
    assert journal.entries() == []
    journal.add(entry)
    assert Journal(path).entries() == [entry]

    journal.update("request-1", operation="operations/1")
    journal.update("request-1", name="runtimes/1")
    assert Journal(path).entries() == [
        JournalEntry("request-1", "T4", 1.0, os.getpid(), name="runtimes/1", operation="operations/1"),
    ]

    other_entry = JournalEntry("request-2", "L4", 2.0, os.getpid(), name="runtimes/2")
    journal.add(other_entry)
    journal.remove("request-1")
    assert Journal(path).entries() == [other_entry]
    journal.remove_name("runtimes/2")
    assert Journal(path).entries() == []


def test_file_is_0600(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config"
    monkeypatch.setenv("PHANTOMGPU_HOME", str(config))
    journal = Journal()
    journal.add(JournalEntry("request-1", "T4", 1.0, os.getpid()))
    path = config / "runtimes.json"

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE((config / "runtimes.json.lock").stat().st_mode) == 0o600
    journal.update("request-1", name="runtimes/1")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_concurrent_writers_and_live_pid_not_orphan(tmp_path: Path, dead_pid: int) -> None:
    path = tmp_path / "runtimes.json"
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    processes = []
    try:
        for worker in range(8):
            process = context.Process(target=_add_entries, args=(path, worker, start))
            process.start()
            processes.append(process)
        start.set()
        for process in processes:
            process.join(timeout=15)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)

    journal = Journal(path)
    entries = journal.entries()
    assert len(entries) == 200
    expected_ids = {f"{worker}-{index}" for worker in range(8) for index in range(25)}
    assert {entry.request_id for entry in entries} == expected_ids

    orphan = JournalEntry("orphan", "L4", 1.0, dead_pid, name="runtimes/orphan")
    live = JournalEntry("live", "T4", 2.0, os.getpid(), name="runtimes/live")
    journal.add(orphan)
    journal.add(live)
    assert journal.orphans({"runtimes/orphan", "runtimes/live"}) == [orphan]


def test_unknown_name_entry_is_orphan_when_pid_dead(tmp_path: Path, dead_pid: int) -> None:
    journal = Journal(tmp_path / "runtimes.json")
    unknown = JournalEntry("unknown", "T4", 1.0, dead_pid)
    journal.add(unknown)
    journal.add(JournalEntry("creating", "T4", 2.0, os.getpid()))
    assert journal.orphans(set()) == [unknown]


def test_prune_keeps_live_pid_missing_from_runtime_list(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "runtimes.json")
    creating = JournalEntry("creating", "T4", 1.0, os.getpid(), name="runtimes/creating")
    journal.add(creating)

    assert journal.prune(set()) == 0
    assert journal.entries() == [creating]


def test_prune_drops_dead_pid_missing_from_runtime_list(tmp_path: Path, dead_pid: int) -> None:
    journal = Journal(tmp_path / "runtimes.json")
    unknown = JournalEntry("unknown", "T4", 1.0, dead_pid)
    listed = JournalEntry("listed", "L4", 2.0, dead_pid, name="runtimes/listed")
    journal.add(unknown)
    journal.add(listed)
    journal.add(JournalEntry("deleted", "T4", 3.0, dead_pid, name="runtimes/deleted"))

    assert journal.prune({"runtimes/listed"}) == 1
    assert journal.entries() == [unknown, listed]


def test_detached_entries_never_orphans(tmp_path: Path, dead_pid: int) -> None:
    journal = Journal(tmp_path / "runtimes.json")
    journal.add(JournalEntry("detached", "T4", 1.0, dead_pid, name="runtimes/detached", mode="detached"))
    journal.add(JournalEntry("unknown", "L4", 2.0, dead_pid, mode="detached"))

    assert journal.orphans({"runtimes/detached"}) == []
