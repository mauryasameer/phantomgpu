class PhantomGPUError(Exception):
    """Base exception for phantomgpu errors."""


class NotLoggedIn(PhantomGPUError):
    """No usable credentials are available."""


class GPUUnavailable(PhantomGPUError):
    """The requested GPU is ineligible or has no capacity."""


class ExecutionTimeout(PhantomGPUError):
    """Remote execution exceeded its time limit."""


class RemoteError(PhantomGPUError):
    """The remote kernel reported an execution error."""

    def __init__(self, ename: str, evalue: str, traceback: list[str]) -> None:
        super().__init__(f"{ename}: {evalue}")
        self.ename = ename
        self.evalue = evalue
        self.traceback = traceback
