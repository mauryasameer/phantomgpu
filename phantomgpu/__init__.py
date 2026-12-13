import os
from importlib.metadata import version

from phantomgpu.auth import authorized_session
from phantomgpu.core.errors import ExecutionTimeout, GPUUnavailable, NotLoggedIn, PhantomGPUError, RemoteError
from phantomgpu.core.interfaces import ColabDevice, ExecutionEvent
from phantomgpu.device import resolve_device
from phantomgpu.journal import Journal
from phantomgpu.providers.colab import API_BASE, ColabProvider

__version__ = version("phantomgpu")


def connect(*, api_base: str | None = None) -> ColabProvider:
    """Connect to Colab using the credentials stored by phantomgpu login."""
    base = api_base or os.getenv("PHANTOMGPU_API_BASE") or API_BASE
    return ColabProvider(authorized_session(), Journal(), api_base=base)


__all__ = [
    "ColabDevice",
    "ExecutionEvent",
    "ExecutionTimeout",
    "GPUUnavailable",
    "NotLoggedIn",
    "PhantomGPUError",
    "RemoteError",
    "__version__",
    "connect",
    "resolve_device",
]
