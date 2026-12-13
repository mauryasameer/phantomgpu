from collections.abc import Iterator
from pathlib import Path

import pytest

import phantomgpu
from phantomgpu import ExecutionEvent
from phantomgpu.core.interfaces import Runtime


class CountingRuntime(Runtime):
    def __init__(self) -> None:
        self.name = "runtimes/test"
        self.close_calls = 0

    def run(self, code: str, *, timeout: float = 3600) -> Iterator[ExecutionEvent]:
        return iter(())

    def upload(self, local: str | Path, remote: str) -> None:
        raise NotImplementedError

    def download(self, remote: str, local: str | Path) -> None:
        raise NotImplementedError

    def close(self) -> None:
        self.close_calls += 1


def test_runtime_context_manager_closes_on_exception_and_keyboardinterrupt() -> None:
    for error in (ValueError("job failed"), KeyboardInterrupt()):
        runtime = CountingRuntime()
        with pytest.raises(type(error)) as raised, runtime as entered:
            assert entered is runtime
            raise error

        assert raised.value is error
        assert runtime.close_calls == 1


def test_version_matches_VERSION_file() -> None:
    assert phantomgpu.__version__ == Path("VERSION").read_text().strip()
