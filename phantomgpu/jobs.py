from __future__ import annotations

import logging
import math
import os
import re
import shutil
import tarfile
import tempfile
import textwrap
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from fnmatch import fnmatchcase
from importlib import resources
from pathlib import Path, PurePosixPath
from threading import Event, Thread
from uuid import uuid4

from phantomgpu.core.errors import PhantomGPUError
from phantomgpu.core.interfaces import ExecutionEvent, Runtime

DEFAULT_EXCLUDES: tuple[str, ...] = (
    ".git", ".venv", "venv", "__pycache__", "*.pyc", "node_modules",
    ".env", ".env.*", "client_secret*.json", "token.json", "*.pem", "*.key", ".DS_Store",
)
REMOTE_ROOT = "/content/phantomgpu"
HEARTBEAT = REMOTE_ROOT + "/heartbeat"
HEARTBEAT_INTERVAL_S = 60
HEARTBEAT_STALE_S = 600
DEFAULT_MAX_HOURS = 6.0
EXIT_MARKER = "__PHANTOMGPU_EXIT__="

_LOGGER = logging.getLogger(__name__)
_EXIT_LINE = re.compile(rf"{re.escape(EXIT_MARKER)}(-?[0-9]+)(?:\n|$)", re.MULTILINE)


def pack_project(root: Path, *, excludes: Iterable[str] = ()) -> Path:
    """Pack regular project files into a temporary archive owned by the caller."""
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    patterns = DEFAULT_EXCLUDES + tuple(excludes)
    archive = Path(tempfile.mkdtemp()) / "job.tar.gz"

    def excluded(path: Path) -> bool:
        relative = path.relative_to(root).as_posix()
        return any(fnmatchcase(path.name, pattern) or fnmatchcase(relative, pattern) for pattern in patterns)

    def fail_walk(error: OSError) -> None:
        raise error

    try:
        with tarfile.open(archive, "w:gz") as bundle:
            for directory, dirs, files in os.walk(root, onerror=fail_walk):
                parent = Path(directory)
                dirs[:] = [name for name in dirs if parent / name != archive.parent and not excluded(parent / name)]
                for name in files:
                    path = parent / name
                    if not excluded(path) and not path.is_symlink() and path.is_file():
                        bundle.add(path, arcname=path.relative_to(root), recursive=False)
    except BaseException:
        shutil.rmtree(archive.parent)
        raise
    return archive


def _publish_heartbeat(rt: Runtime, local: Path, remote: PurePosixPath) -> None:
    local.write_text(str(time.time()))
    rt.upload(local, str(remote))


def _heartbeat_loop(rt: Runtime, local: Path, remote: PurePosixPath, done: Event) -> None:
    while not done.wait(HEARTBEAT_INTERVAL_S):
        try:
            _publish_heartbeat(rt, local, remote)
        except (OSError, PhantomGPUError):
            _LOGGER.warning("Could not update the runtime heartbeat.")


@contextmanager
def _watchdog(
    rt: Runtime,
    remote: PurePosixPath,
    pidfile: PurePosixPath,
    stop_file: PurePosixPath,
    max_hours: float,
    local_heartbeat: Path,
    on_event: Callable[[ExecutionEvent], None],
    *,
    self_stop: bool = True,
) -> Iterator[None]:
    heartbeat = remote / "heartbeat"
    watchdog = remote / "watchdog.py"
    with resources.as_file(resources.files("phantomgpu.remote") / "watchdog.py") as script:
        rt.upload(script, str(watchdog))
    watchdog_args = [
        str(watchdog), "--heartbeat", str(heartbeat), "--stale", str(HEARTBEAT_STALE_S),
        "--max-hours", str(max_hours), "--pidfile", str(pidfile), "--stop-file", str(stop_file),
    ]
    if not self_stop:
        watchdog_args.append("--no-self-stop")
    start_watchdog = textwrap.dedent(f"""\
        import subprocess
        import sys

        subprocess.Popen(
            ["nohup", sys.executable, *{watchdog_args!r}], start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        """)

    _publish_heartbeat(rt, local_heartbeat, heartbeat)
    for event in rt.run(start_watchdog):
        on_event(event)
    done = Event()
    thread = Thread(target=_heartbeat_loop, args=(rt, local_heartbeat, heartbeat, done), daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def _stop_watchdog(rt: Runtime, local_heartbeat: Path, stop_file: PurePosixPath) -> None:
    try:
        rt.upload(local_heartbeat, str(stop_file))
    except (OSError, PhantomGPUError):
        _LOGGER.warning("Could not stop the runtime watchdog.")


def _run_command(
    rt: Runtime,
    args: list[str],
    job_dir: PurePosixPath,
    pidfile: PurePosixPath,
    stop_file: PurePosixPath,
    timeout: float,
    on_event: Callable[[ExecutionEvent], None],
) -> int:
    code = textwrap.dedent(f"""\
        import os
        import signal
        import subprocess
        import sys
        from contextlib import suppress
        from pathlib import Path
        from threading import Thread

        job_dir = {str(job_dir)!r}
        pidfile = Path({str(pidfile)!r})
        stop_file = Path({str(stop_file)!r})
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = job_dir + os.pathsep + pythonpath if pythonpath else job_dir

        def forward(pipe, stream):
            for line in pipe:
                stream.write(line)
                stream.flush()

        def execute_command():
            if stop_file.exists():
                return -signal.SIGKILL
            with subprocess.Popen(
                [sys.executable, *{args!r}], cwd=job_dir, env=env, start_new_session=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
            ) as process:
                tmp_pidfile = pidfile.with_suffix(".tmp")
                tmp_pidfile.write_text(str(process.pid))
                tmp_pidfile.replace(pidfile)
                # The watchdog may have expired before it could see the new PID.
                if stop_file.exists():
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                stderr = Thread(target=forward, args=(process.stderr, sys.stderr))
                stderr.start()
                forward(process.stdout, sys.stdout)
                stderr.join()
                status = process.wait()
                pidfile.unlink()
                return status

        sys.stdout.write({EXIT_MARKER!r} + str(execute_command()) + "\\n")
        sys.stdout.flush()
        """)
    exit_code = None
    pending = ""

    def read_status(match: re.Match[str]) -> str:
        nonlocal exit_code
        exit_code = int(match[1])
        return ""

    for event in rt.run(code, timeout=timeout):
        if event.kind != "stdout":
            on_event(event)
            continue
        complete, newline, pending = (pending + event.content["text"]).rpartition("\n")
        output = _EXIT_LINE.sub(read_status, complete + newline)
        if output:
            on_event(ExecutionEvent("stdout", {"text": output}))
    output = _EXIT_LINE.sub(read_status, pending)
    if output:
        on_event(ExecutionEvent("stdout", {"text": output}))
    if exit_code is None:
        raise PhantomGPUError("The runtime did not report the job exit code.")
    return exit_code


def _output_path(root: Path, relative: PurePosixPath) -> Path:
    destination = root.joinpath(*relative.parts)
    if relative.is_absolute() or ".." in relative.parts or not destination.resolve().is_relative_to(root.resolve()):
        raise PhantomGPUError(f"Output path must stay inside {root}.")
    return destination


def _fetch_output(
    rt: Runtime, remote: PurePosixPath, destination: Path, local_archive: Path, remote_archive: PurePosixPath
) -> None:
    code = textwrap.dedent(f"""\
        import sys
        import tarfile
        from pathlib import Path

        source = Path({str(remote)!r})
        if source.is_dir():
            with tarfile.open({str(remote_archive)!r}, "w:gz") as archive:
                archive.add(source, arcname=".")
            sys.stdout.write("directory\\n")
        """)
    result = "".join(event.content["text"] for event in rt.run(code) if event.kind == "stdout")
    if result.strip() != "directory":
        destination.parent.mkdir(parents=True, exist_ok=True)
        rt.download(str(remote), destination)
        return

    rt.download(str(remote_archive), local_archive)
    with tarfile.open(local_archive, "r:gz") as archive:
        for member in archive:
            path = _output_path(destination, PurePosixPath(member.name))
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target)
            else:
                raise PhantomGPUError(f"Unsupported file type in fetched archive: {member.name}")


def run_job(
    rt: Runtime,
    root: Path,
    entry: str,
    args: list[str],
    *,
    module: bool = False,
    requirements: Path | None,
    fetch: list[str],
    excludes: list[str],
    max_hours: float = DEFAULT_MAX_HOURS,
    on_event: Callable[[ExecutionEvent], None],
    remote_root: str = REMOTE_ROOT,
    self_stop: bool = True,
) -> int:
    """Run an attached Python job and collect requested paths from its working directory."""
    max_seconds = max_hours * 3600
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise PhantomGPUError("max-hours must be a positive finite number.")
    remote = PurePosixPath(remote_root)
    job_dir = remote / "job"
    pidfile = remote / "job.pid"
    stop_file = remote / f"watchdog-{uuid4().hex}.stop"
    output = Path("phantomgpu-out")
    destinations = [(PurePosixPath(path), _output_path(output, PurePosixPath(path))) for path in fetch]

    archive = pack_project(root, excludes=excludes)
    try:
        rt.upload(archive, str(remote / "job.tar.gz"))
    finally:
        shutil.rmtree(archive.parent)
    extract = textwrap.dedent(f"""\
        import shutil
        import subprocess
        from pathlib import Path

        job_dir = Path({str(job_dir)!r})
        if job_dir.exists():
            shutil.rmtree(job_dir)
        job_dir.mkdir()
        Path({str(pidfile)!r}).unlink(missing_ok=True)
        subprocess.run(["tar", "-xzf", {str(remote / 'job.tar.gz')!r}, "-C", str(job_dir)], check=True)
        """)
    for event in rt.run(extract):
        on_event(event)

    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        local_heartbeat = scratch / "heartbeat"
        command_finished = False
        timeout = max(3600, max_seconds + 60)
        try:
            with _watchdog(rt, remote, pidfile, stop_file, max_hours, local_heartbeat, on_event, self_stop=self_stop):
                if requirements is not None:
                    remote_requirements = remote / "requirements.txt"
                    rt.upload(requirements, str(remote_requirements))
                    install = ["-m", "pip", "install", "-q", "-r", str(remote_requirements)]
                    code = _run_command(rt, install, job_dir, pidfile, stop_file, timeout, on_event)
                    if code:
                        command_finished = True
                        raise PhantomGPUError(f"Requirements installation exited with code {code}.")
                command = ["-m", entry, *args] if module else [entry, *args]
                code = _run_command(rt, command, job_dir, pidfile, stop_file, timeout, on_event)
                command_finished = True
                for path, destination in destinations:
                    _fetch_output(rt, job_dir / path, destination, scratch / "fetch.tar.gz", remote / "fetch.tar.gz")
                return code
        finally:
            if command_finished:
                _stop_watchdog(rt, local_heartbeat, stop_file)
