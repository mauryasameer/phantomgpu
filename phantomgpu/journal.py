import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from phantomgpu.auth import config_dir


@dataclass
class JournalEntry:
    request_id: str
    accelerator: str
    created_at: float
    pid: int
    name: str | None = None
    operation: str | None = None
    mode: str = "attached"


class Journal:
    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            path = config_dir() / "runtimes.json"
        self._path = path
        self._lock_path = path.with_name(f"{path.name}.lock")

    def add(self, entry: JournalEntry) -> None:
        with self._edit() as entries:
            entries[entry.request_id] = entry

    def update(self, request_id: str, **fields: Any) -> None:
        with self._edit() as entries:
            entries[request_id] = replace(entries[request_id], **fields)

    def remove(self, request_id: str) -> None:
        with self._edit() as entries:
            entries.pop(request_id, None)

    def entries(self) -> list[JournalEntry]:
        return list(self._read().values())

    def orphans(self, live_names: set[str]) -> list[JournalEntry]:
        return [
            entry
            for entry in self.entries()
            if entry.mode != "detached" and (entry.name is None or entry.name in live_names) and _pid_is_dead(entry.pid)
        ]

    def prune(self, live_names: set[str]) -> int:
        with self._edit() as entries:
            deleted = [
                key
                for key, entry in entries.items()
                if entry.name is not None and entry.name not in live_names and _pid_is_dead(entry.pid)
            ]
            for request_id in deleted:
                del entries[request_id]
            return len(deleted)

    def remove_orphan(self, request_id: str, name: str) -> None:
        with self._edit() as entries:
            matching = [
                key
                for key, entry in entries.items()
                if (key == request_id or entry.name == name) and _pid_is_dead(entry.pid)
            ]
            for key in matching:
                del entries[key]

    def remove_name(self, name: str) -> None:
        with self._edit() as entries:
            matching = [key for key, entry in entries.items() if entry.name == name]
            for request_id in matching:
                del entries[request_id]

    def _read(self) -> dict[str, JournalEntry]:
        try:
            with self._path.open(encoding="utf-8") as file:
                data = json.load(file)
        except FileNotFoundError:
            return {}
        return {request_id: JournalEntry(**entry) for request_id, entry in data.items()}

    @contextmanager
    def _edit(self) -> Iterator[dict[str, JournalEntry]]:
        self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with os.fdopen(os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o600), "r+b") as lock:
            os.fchmod(lock.fileno(), 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = self._read()
            yield entries
            self._write(entries)

    def _write(self, entries: dict[str, JournalEntry]) -> None:
        file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._path.parent, delete=False)
        temp_path = Path(file.name)
        try:
            with file:
                os.fchmod(file.fileno(), 0o600)
                json.dump({request_id: asdict(entry) for request_id, entry in entries.items()}, file)
            os.replace(temp_path, self._path)
        finally:
            temp_path.unlink(missing_ok=True)


def _pid_is_dead(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        # The process exists, but belongs to a user we cannot signal.
        return False
    return False
