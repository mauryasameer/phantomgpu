from importlib.metadata import version

from phantomgpu.core.errors import ExecutionTimeout, GPUUnavailable, NotLoggedIn, PhantomGPUError, RemoteError
from phantomgpu.core.interfaces import ColabDevice, ExecutionEvent
from phantomgpu.device import resolve_device

__version__ = version("phantomgpu")

__all__ = [
    "ColabDevice",
    "ExecutionEvent",
    "ExecutionTimeout",
    "GPUUnavailable",
    "NotLoggedIn",
    "PhantomGPUError",
    "RemoteError",
    "__version__",
    "resolve_device",
]
