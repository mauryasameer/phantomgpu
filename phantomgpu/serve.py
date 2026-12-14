from __future__ import annotations

import base64
import json
import logging
import math
import os
import secrets
import socket
import textwrap
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event, Lock, Thread
from typing import Any
from uuid import uuid4

from phantomgpu import jobs
from phantomgpu.auth import config_dir
from phantomgpu.core.errors import ExecutionTimeout, GPUUnavailable, PhantomGPUError, RemoteError
from phantomgpu.core.interfaces import ExecutionEvent, Runtime
from phantomgpu.fit import fit
from phantomgpu.jobs import DEFAULT_MAX_HOURS
from phantomgpu.providers.colab import ColabRuntime, _check_response

_LOGGER = logging.getLogger(__name__)
_LOOPBACK = "127.0.0.1"
_VLLM_PORT = 8000
_READY_TIMEOUT_S = 900
_REQUEST_TIMEOUT_S = 600
_LOCK_TIMEOUT_S = 300
_MAX_BODY_BYTES = 5 * 1024 * 1024
_ROUTES = {
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
}

_RELAY_CELL = textwrap.dedent("""\
    from base64 import b64decode, b64encode
    from http.client import HTTPConnection
    import sys

    def _pgpu_relay():
        connection = HTTPConnection({host!r}, {port}, timeout={timeout})
        try:
            body = b64decode({body!r}) if {method!r} == "POST" else None
            connection.request(
                {method!r}, {path!r}, body=body,
                headers={{"Authorization": "Bearer " + _pgpu_vllm_key, "Content-Type": "application/json"}},
            )
            with connection.getresponse() as response:
                content_type = response.getheader("Content-Type", "application/json")
                sys.stdout.write(f"__PGPU_STATUS__={{response.status}} {{content_type}}\\n")
                sys.stdout.flush()
                streaming = content_type.split(";", 1)[0].strip().lower() == "text/event-stream"
                read_chunk = response.readline if streaming else lambda: response.read(32768)
                for chunk in iter(read_chunk, b""):
                    sys.stdout.write("__PGPU_CHUNK__=" + b64encode(chunk).decode("ascii") + "\\n")
                    sys.stdout.flush()
                sys.stdout.write("__PGPU_END__\\n")
                sys.stdout.flush()
        finally:
            connection.close()

    _pgpu_relay()
    """)


def _gpu_info(rt: Runtime) -> tuple[str, float, float]:
    code = textwrap.dedent("""\
        import subprocess
        import sys

        result = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits",
        ], text=True)
        sys.stdout.write(result)
        """)
    output = "".join(event.content["text"] for event in rt.run(code, timeout=60) if event.kind == "stdout")
    try:
        name, mib, capability = output.strip().splitlines()[0].split(",")
        return name.strip(), float(mib) * 1024**2 / 1e9, float(capability)
    except (IndexError, ValueError):
        raise PhantomGPUError("Could not read GPU memory and compute capability from nvidia-smi.") from None


def _log_output(event: ExecutionEvent) -> None:
    if event.kind in {"stdout", "stderr"}:
        _LOGGER.info("%s", event.content["text"].rstrip("\n"))


def _start_vllm(rt: Runtime, command: list[str], pidfile: PurePosixPath, model_id: str) -> None:
    code = textwrap.dedent(f"""\
        import json
        import os
        import secrets
        import subprocess
        import sys
        import time
        from http.client import HTTPConnection, HTTPException
        from pathlib import Path
        from threading import Thread

        _pgpu_vllm_key = secrets.token_urlsafe(32)

        def _pgpu_start():
            log = bytearray()
            try:
                process = subprocess.Popen(
                    {command!r}, env=dict(os.environ, VLLM_API_KEY=_pgpu_vllm_key),
                    start_new_session=True, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
            except OSError as error:
                return {{"log_tail": str(error)[-3000:]}}
            Path({str(pidfile)!r}).write_text(str(process.pid))

            def drain_log():
                with process.stdout as pipe:
                    for chunk in iter(lambda: pipe.read1(4096), b""):
                        log.extend(chunk)
                        del log[:-16384]

            reader = Thread(target=drain_log, daemon=True)
            reader.start()
            deadline = time.monotonic() + {_READY_TIMEOUT_S}
            while process.poll() is None and (remaining := deadline - time.monotonic()) > 0:
                connection = HTTPConnection({_LOOPBACK!r}, {_VLLM_PORT}, timeout=min(2, remaining))
                try:
                    connection.request("GET", "/v1/models", headers={{"Authorization": "Bearer " + _pgpu_vllm_key}})
                    with connection.getresponse() as response:
                        if response.status == 200:
                            models = json.load(response).get("data", [])
                            if any(model.get("id") == {model_id!r} for model in models):
                                return {{"ready": True}}
                except (OSError, HTTPException, ValueError):
                    pass
                finally:
                    connection.close()
                time.sleep(max(0, min(1, deadline - time.monotonic())))

            if process.poll() is not None:
                reader.join(timeout=2)
            tail = bytes(log).decode("utf-8", errors="replace")
            return {{"log_tail": tail.replace(_pgpu_vllm_key, "[redacted]")[-3000:]}}

        sys.stdout.write(json.dumps(_pgpu_start()) + "\\n")
        sys.stdout.flush()
        """)
    try:
        output = "".join(
            event.content["text"]
            for event in rt.run(code, timeout=_READY_TIMEOUT_S + 10)
            if event.kind == "stdout"
        )
        result = json.loads(output)
    except (RemoteError, ValueError):
        raise PhantomGPUError("Could not start vLLM on the runtime.") from None
    if not result.get("ready"):
        tail = result["log_tail"].rstrip()
        raise PhantomGPUError("vLLM failed to become ready." + (f"\n{tail}" if tail else ""))


def _stdout_lines(events: Iterator[ExecutionEvent]) -> Iterator[str]:
    pending = ""
    for event in events:
        if event.kind != "stdout":
            continue
        *lines, pending = (pending + event.content["text"]).split("\n")
        yield from lines


class _RelayServer(ThreadingHTTPServer):
    request_queue_size = 64

    def __init__(self, port: int, rt: Runtime, key: str) -> None:
        super().__init__((_LOOPBACK, port), _RelayHandler)
        self.rt = rt
        self.authorization = f"Bearer {key}".encode("ascii")
        self.kernel_lock = Lock()
        self.stopping = Event()
        self._clients_lock = Lock()
        self._clients: set[socket.socket] = set()

    def process_request_thread(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        with self._clients_lock:
            if self.stopping.is_set():
                self.shutdown_request(request)
                return
            self._clients.add(request)
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._clients_lock:
                self._clients.discard(request)

    def stop(self) -> None:
        self.stopping.set()
        self.shutdown()
        try:
            # ColabRuntime.run already uses this kernel endpoint on execution timeout.
            if self.kernel_lock.locked() and isinstance(self.rt, ColabRuntime) and self.rt._kernel_id is not None:
                response = self.rt._request(
                    "POST", f"/api/kernels/{self.rt._kernel_id}/interrupt", deadline=time.monotonic() + 5,
                )
                _check_response(response)
        except (OSError, PhantomGPUError):
            _LOGGER.warning("Could not interrupt the Colab kernel during relay shutdown.")
        finally:
            with self._clients_lock:
                for client in self._clients:
                    with suppress(OSError):
                        client.shutdown(socket.SHUT_RDWR)
            # Give the interrupted cell time to return before closing its websocket.
            if self.kernel_lock.acquire(timeout=5):
                self.kernel_lock.release()


class _RelayHandler(BaseHTTPRequestHandler):
    server: _RelayServer
    timeout = _REQUEST_TIMEOUT_S

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _respond(self, status: int, content_type: str, body: bytes | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if body is not None:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body is not None:
            self.wfile.write(body)

    def _json(self, status: int, document: dict[str, Any]) -> None:
        self._respond(status, "application/json", json.dumps(document).encode("utf-8"))

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": {"message": message}})

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        if code == 501:
            self._error(404, "not found")
        else:
            super().send_error(code, message, explain)

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def _handle(self) -> None:
        try:
            path = self.path.partition("?")[0]
            if self.command == "GET" and path == "/health":
                self._json(200, {"status": "ok"})
                return
            if (self.command, path) not in _ROUTES:
                self._error(404, "not found")
                return
            authorization = self.headers.get("Authorization", "").encode("utf-8")
            if not secrets.compare_digest(authorization, self.server.authorization):
                self._error(401, "invalid API key")
                return
            body = b""
            if self.command == "POST":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length < 0:
                        raise ValueError
                except ValueError:
                    self._error(400, "invalid Content-Length")
                    return
                if length > _MAX_BODY_BYTES:
                    self._error(413, "request body exceeds 5 MiB")
                    return
                body = self.rfile.read(length)
                if len(body) != length:
                    self._error(400, "incomplete request body")
                    return
            if not self.server.kernel_lock.acquire(timeout=_LOCK_TIMEOUT_S):
                self._error(503, "relay busy")
                return
            try:
                if not self.server.stopping.is_set():
                    self._relay(path, body)
            finally:
                self.server.kernel_lock.release()
        except (ConnectionError, TimeoutError):
            return

    def _relay(self, path: str, body: bytes) -> None:
        code = _RELAY_CELL.format(
            host=_LOOPBACK, port=_VLLM_PORT, timeout=_REQUEST_TIMEOUT_S,
            method=self.command, path=path, body=base64.b64encode(body).decode("ascii"),
        )
        chunks = bytearray()
        status = None
        content_type = ""
        streaming = ended = False
        client_connected = True
        error_status, error = 502, "runtime relay failed"
        try:
            for line in _stdout_lines(self.server.rt.run(code, timeout=_REQUEST_TIMEOUT_S)):
                if line.startswith("__PGPU_STATUS__="):
                    status_text, _, content_type = line.removeprefix("__PGPU_STATUS__=").partition(" ")
                    status = int(status_text)
                    streaming = content_type.split(";", 1)[0].strip().lower() == "text/event-stream"
                    if streaming:
                        try:
                            self._respond(status, content_type)
                        except (ConnectionError, TimeoutError):
                            client_connected = False
                elif line.startswith("__PGPU_CHUNK__="):
                    chunk = base64.b64decode(line.removeprefix("__PGPU_CHUNK__="), validate=True)
                    if not streaming:
                        chunks.extend(chunk)
                    elif client_connected:
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (ConnectionError, TimeoutError):
                            # Drain the cell to idle before allowing the next request on the kernel.
                            client_connected = False
                elif line == "__PGPU_END__":
                    ended = True
        except ExecutionTimeout:
            error_status, error = 504, "runtime relay timed out"
        except (PhantomGPUError, ValueError, OSError):
            pass
        else:
            if ended and status is not None:
                if not streaming:
                    self._respond(status, content_type, bytes(chunks))
                return
        if not streaming and not self.server.stopping.is_set():
            self._error(error_status, error)


@contextmanager
def _endpoint(path: Path, base_url: str, model_id: str, rt: Runtime, key: str) -> Iterator[None]:
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        inode = os.fstat(file.fileno()).st_ino
        try:
            os.fchmod(file.fileno(), 0o600)
            json.dump({
                "base_url": base_url, "model": model_id, "runtime": rt.name, "pid": os.getpid(),
                "started_at": time.time(), "api_key": key,
            }, file)
            file.close()
            temporary.replace(path)
            yield
        finally:
            temporary.unlink(missing_ok=True)
            with suppress(FileNotFoundError):
                if path.stat().st_ino == inode:
                    path.unlink()


def serve(
    rt: Runtime,
    model_id: str,
    *,
    port: int = 8765,
    max_model_len: int | None = None,
    max_hours: float = DEFAULT_MAX_HOURS,
    on_ready: Callable[[str, str], None],
) -> None:
    """Run a local OpenAI-compatible relay and close its runtime on exit."""
    with rt:
        max_seconds = max_hours * 3600
        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise PhantomGPUError("max-hours must be a positive finite number.")
        if not 0 <= port <= 65535:
            raise PhantomGPUError("port must be between 0 and 65535.")
        if max_model_len is not None and max_model_len <= 0:
            raise PhantomGPUError("max-model-len must be a positive number.")
        gpu, gpu_gb, capability = _gpu_info(rt)
        if max_model_len is None:
            max_model_len = fit(model_id, gpu_gb).max_model_len
            if max_model_len is None:
                raise GPUUnavailable(f"{model_id} does not fit on {gpu}. Choose a larger GPU with --gpu.")
        remote = PurePosixPath(jobs.REMOTE_ROOT) / f"serve-{uuid4().hex}"
        pidfile = remote / "vllm.pid"
        stop_file = remote / "watchdog.stop"
        for _ in rt.run(f"from pathlib import Path\nPath({str(remote)!r}).mkdir(parents=True, exist_ok=True)"):
            pass
        if jobs._run_command(rt, ["-m", "pip", "install", "-q", "vllm"], remote, pidfile, stop_file, 3600, _log_output):
            raise PhantomGPUError("vLLM installation failed.")
        _start_vllm(rt, [
            "vllm", "serve", model_id, "--host", _LOOPBACK, "--port", str(_VLLM_PORT),
            "--dtype", "half" if capability < 8 else "auto", "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", "0.90",
        ], pidfile, model_id)

        key = secrets.token_urlsafe(32)
        endpoint = config_dir() / "endpoints.json"
        with TemporaryDirectory() as tmp:
            heartbeat = Path(tmp) / "heartbeat"
            try:
                with jobs._watchdog(rt, remote, pidfile, stop_file, max_hours, heartbeat, _log_output):
                    deadline = time.monotonic() + max_seconds
                    with _RelayServer(port, rt, key) as relay, ExitStack() as cleanup:
                        thread = Thread(target=relay.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                        thread.start()
                        try:
                            base_url = f"http://{_LOOPBACK}:{relay.server_port}/v1"
                            cleanup.enter_context(_endpoint(endpoint, base_url, model_id, rt, key))
                            on_ready(base_url, key)
                            relay.stopping.wait(max(0, deadline - time.monotonic()))
                        finally:
                            relay.stop()
            finally:
                if heartbeat.exists():
                    jobs._stop_watchdog(rt, heartbeat, stop_file)
