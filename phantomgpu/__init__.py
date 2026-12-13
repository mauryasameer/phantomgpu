from importlib.metadata import version

from phantomgpu.core.errors import ExecutionTimeout, GPUUnavailable, NotLoggedIn, PhantomGPUError, RemoteError
from phantomgpu.core.interfaces import ColabDevice, ExecutionEvent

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
]
