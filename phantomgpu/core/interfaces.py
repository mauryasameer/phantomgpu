from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

EventKind = Literal["stdout", "stderr", "display_data", "execute_result", "error"]


@dataclass(frozen=True)
class ExecutionEvent:
    """A kernel event. Standard output and error content use the key `text`."""

    kind: EventKind
    content: dict[str, Any]


@dataclass(frozen=True)
class ColabDevice:
    """A Colab device with an uppercase accelerator name such as `T4`."""

    accelerator: str


class Runtime(ABC):
    """An active compute runtime identified by its provider resource name."""

    name: str

    @abstractmethod
    def run(self, code: str, *, timeout: float = 3600) -> Iterator[ExecutionEvent]:
        """Execute code and stream kernel events."""

    @abstractmethod
    def upload(self, local: str | Path, remote: str) -> None:
        """Copy a local file to the runtime."""

    @abstractmethod
    def download(self, remote: str, local: str | Path) -> None:
        """Copy a file from the runtime to local storage."""

    @abstractmethod
    def close(self) -> None:
        """Delete the runtime. Repeated calls succeed."""

    def __enter__(self) -> Runtime:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class ComputeProvider(ABC):
    """Provision and manage compute runtimes."""

    @abstractmethod
    def accelerators(self) -> list[str]:
        """List eligible accelerators."""

    @abstractmethod
    def runtime(self, device: str | ColabDevice, *, shape: str = "SHAPE_STANDARD") -> Runtime:
        """Provision a runtime using the uppercased accelerator name."""

    @abstractmethod
    def list_runtimes(self) -> list[str]:
        """List runtime resource names."""

    @abstractmethod
    def delete_runtime(self, name: str) -> None:
        """Delete the named runtime. A missing runtime counts as success."""
