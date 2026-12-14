import ast
import base64
import hashlib
import json
import signal
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from typing import Any, TextIO
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

_PROXY_TOKEN = "X-Colab-Runtime-Proxy-Token"
_CLIENT_AGENT = "X-Colab-Client-Agent"
_ERROR = {"ename": "ValueError", "evalue": "fake error", "traceback": ["fake traceback"]}
ACTIVE_RUNTIME_ERROR = {
    "code": 9,
    "message": "CreateAssignment: attempted assignment that exceeded maximum concurrent assignments",
    "details": [{"reason": "TOO_MANY_ACTIVE_RUNTIMES"}],
}


@dataclass
class RecordedRequest:
    method: str
    path: str
    query: dict[str, list[str]]
    body: dict[str, Any]


class FakeColab:
    def __init__(
        self,
        *,
        token_lifetime: float = 3600,
        eligible: tuple[str, ...] = ("T4", "L4", "A100", "G4"),
        exec_real: bool = False,
        persistent_kernel: bool = False,
        split_stdout: bool = False,
    ) -> None:
        self.token_lifetime = token_lifetime
        self.eligible = eligible
        self.exec_real = exec_real
        self.persistent_kernel = persistent_kernel
        self.split_stdout = split_stdout
        self.kernel: subprocess.Popen[str] | None = None
        self.create_failures: list[tuple[int, str | dict[str, Any]]] = []
        self.operation_error: dict[str, Any] | None = None
        self.operation_http_status = 200
        self.retry_after: str | None = None
        self.pending_waits = 0
        self.on_create: Callable[[], None] | None = None
        self.drop_websocket = False
        self.idle_first = False
        self.reject_rest_once = False
        self.reject_websocket_once = False
        self.requests: list[RecordedRequest] = []
        self.websocket_headers: list[tuple[str | None, bool]] = []
        self.websocket_sessions: list[str] = []
        self.kernel_messages: list[str] = []
        self.runtimes: dict[str, dict[str, Any]] = {}
        self._expires: dict[str, float] = {}
        self.operations: dict[str, str | None] = {}
        self.request_operations: dict[str, str] = {}
        self.contents: dict[str, dict[str, Any]] = {}
        self.buffered: dict[str, list[dict[str, Any]]] = {}
        self._servers: list[tuple[ThreadingHTTPServer, Thread]] = []

    @property
    def calls(self) -> list[tuple[str, str]]:
        return [(r.method, r.path) for r in self.requests]

    def start(self) -> None:
        try:
            self.jupyter_base = self._serve(_JupyterHandler)
            self.api_base = self._serve(_APIHandler)
        except OSError:
            self.stop()
            raise

    def stop(self) -> None:
        self.stop_kernel()
        for server, thread in self._servers:
            server.shutdown()
            thread.join(timeout=1)
            server.server_close()
        self._servers.clear()

    def stop_kernel(self) -> None:
        if self.kernel is not None:
            with self.kernel as process:
                if process.poll() is None:
                    process.kill()
            self.kernel = None

    def _serve(self, handler: type[BaseHTTPRequestHandler]) -> str:
        server = _Server(handler, self)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self._servers.append((server, thread))
        return f"http://127.0.0.1:{server.server_port}"

    def issue_token(self, name: str) -> None:
        token = uuid4().hex
        expires = time.time() + self.token_lifetime
        self._expires[token] = expires
        self.runtimes[name]["connectionInfo"] = {
            "url": self.jupyter_base,
            "token": token,
            "expireTime": datetime.fromtimestamp(expires, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        }

    def valid_token(self, token: str | None) -> bool:
        return token is not None and self._expires.get(token, 0) > time.time()


class _Server(ThreadingHTTPServer):
    def __init__(self, handler: type[BaseHTTPRequestHandler], fake: FakeColab) -> None:
        super().__init__(("127.0.0.1", 0), handler)
        self.fake = fake


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def handle(self) -> None:
        try:
            super().handle()
        except ConnectionError:
            # Interrupted requests can close the connection before reading the response body.
            return

    def log_message(self, format: str, *args: object) -> None:
        # The fake records method, path and body without logging request headers.
        return

    def _request(self) -> RecordedRequest:
        url = urlsplit(self.path)
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else {}
        request = RecordedRequest(self.command, unquote(url.path), parse_qs(url.query), body)
        self.server.fake.requests.append(request)
        return request

    def _reply(self, status: int, body: dict[str, Any] | None = None, *, retry_after: str | None = None) -> None:
        data = json.dumps(body).encode() if body is not None else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if retry_after is not None:
            self.send_header("Retry-After", retry_after)
        self.end_headers()
        self.wfile.write(data)


class _APIHandler(_Handler):
    def do_GET(self) -> None:
        request = self._request()
        fake = self.server.fake
        if self.headers.get(_CLIENT_AGENT) != "phantomgpu":
            self._reply(403)
        elif request.path == "/v1beta/runtimespecs":
            specs = [
                (accelerator, "VARIANT_GPU", shape, True)
                for accelerator in fake.eligible
                for shape in ("SHAPE_STANDARD", "SHAPE_HIGHMEM")
            ] + [
                ("H100", "VARIANT_GPU", "SHAPE_STANDARD", False),
                ("V6E1", "VARIANT_TPU", "SHAPE_STANDARD", True),
            ]
            self._reply(
                200,
                {
                    "runtimeSpecs": [
                        {"key": {"accelerator": accelerator, "variant": variant, "shape": shape}, "eligible": eligible}
                        for accelerator, variant, shape, eligible in specs
                    ]
                },
            )
        elif request.path == "/v1beta/runtimes":
            self._reply(200, {"runtimes": [dict(runtime, name=name) for name, runtime in fake.runtimes.items()]})
        elif request.path.startswith("/v1/operations/"):
            operation = request.path.removeprefix("/v1/").removesuffix(":wait")
            name = fake.operations[operation]
            data = self._operation(operation)
            if request.path.endswith(":wait"):
                if fake.pending_waits:
                    fake.pending_waits -= 1
                elif name is None:
                    if fake.operation_http_status != 200:
                        self._reply(fake.operation_http_status, {"error": fake.operation_error})
                        return
                    data.update(done=True, error=fake.operation_error)
                else:
                    data.update(done=True, response=fake.runtimes[name])
            self._reply(200, data)
        else:
            name = request.path.removeprefix("/v1beta/")
            if name not in fake.runtimes:
                self._reply(404)
                return
            fake.issue_token(name)
            self._reply(200, fake.runtimes[name])

    def do_POST(self) -> None:
        request = self._request()
        fake = self.server.fake
        if self.headers.get(_CLIENT_AGENT) != "phantomgpu":
            self._reply(403)
            return
        if request.path != "/v1beta/runtimes" or not request.query.get("requestId"):
            self._reply(400)
            return
        if fake.on_create is not None:
            fake.on_create()
        if fake.create_failures:
            status, error = fake.create_failures.pop(0)
            error = {"status": error} if isinstance(error, str) else error
            self._reply(status, {"error": error}, retry_after=fake.retry_after)
            return
        request_id = request.query["requestId"][0]
        operation = fake.request_operations.get(request_id)
        if operation is None:
            number = len(fake.operations) + 1
            operation = f"operations/{number}"
            name = f"runtimes/{number}" if fake.operation_error is None else None
            fake.request_operations[request_id] = operation
            fake.operations[operation] = name
            if name is not None:
                fake.runtimes[name] = {"name": name, "runtimeSpec": request.body["runtimeSpec"]}
                fake.issue_token(name)
        self._reply(200, self._operation(operation))

    def _operation(self, operation: str) -> dict[str, Any]:
        name = self.server.fake.operations[operation]
        data: dict[str, Any] = {"name": operation, "done": False}
        if name is not None:
            data["metadata"] = {"runtime": name}
        return data

    def do_DELETE(self) -> None:
        request = self._request()
        if self.headers.get(_CLIENT_AGENT) != "phantomgpu":
            self._reply(403)
            return
        name = request.path.removeprefix("/v1beta/")
        runtime = self.server.fake.runtimes.pop(name, None)
        if runtime is not None:
            self.server.fake.stop_kernel()
        self._reply(200 if runtime is not None else 404, {})


class _JupyterHandler(_Handler):
    def _authorized(self, *, websocket: bool = False) -> bool:
        fake = self.server.fake
        agent, origin = self.headers.get(_CLIENT_AGENT), "Origin" in self.headers
        if websocket:
            fake.websocket_headers.append((agent, origin))
        if agent != "phantomgpu" or (websocket and origin) or "Authorization" in self.headers:
            self._reply(403)
            return False
        token = self.headers.get(_PROXY_TOKEN)
        if token is None or not fake.valid_token(token):
            self._reply(401)
            return False
        if websocket and fake.reject_websocket_once:
            fake.reject_websocket_once = False
            fake._expires.pop(token, None)
            self._reply(403)
            return False
        if not websocket and fake.reject_rest_once:
            fake.reject_rest_once = False
            fake._expires.pop(token, None)
            self._reply(401)
            return False
        return True

    def do_GET(self) -> None:
        request = self._request()
        upgrade = request.path == "/api/kernels/fake-kernel/channels"
        if not self._authorized(websocket=upgrade):
            return
        if upgrade:
            self._websocket(request.query["session_id"][0])
        elif request.path.startswith("/api/contents/"):
            path = request.path.removeprefix("/api/contents/")
            fake = self.server.fake
            document = fake.contents.get(path)
            if fake.exec_real and (local := Path("/") / path).is_file():
                content = base64.b64encode(local.read_bytes()).decode()
                document = {"type": "file", "format": "base64", "content": content}
            if document is None:
                self._reply(404)
            elif document["type"] == "file" and request.query != {"format": ["base64"], "type": ["file"]}:
                self._reply(400)
            else:
                self._reply(200, document)
        else:
            self._reply(404)

    def do_POST(self) -> None:
        request = self._request()
        if not self._authorized():
            return
        fake = self.server.fake
        if request.path == "/api/kernels":
            if fake.persistent_kernel and fake.kernel is None:
                fake.kernel = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("kernel.py"))],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                )
            self._reply(201, {"id": "fake-kernel", "name": "python3"})
        elif request.path == "/api/kernels/fake-kernel/interrupt":
            if fake.kernel is not None and fake.kernel.poll() is None:
                fake.kernel.send_signal(signal.SIGINT)
            self._reply(204)
        else:
            self._reply(404)

    def do_PUT(self) -> None:
        request = self._request()
        if not self._authorized():
            return
        if not request.path.startswith("/api/contents/"):
            self._reply(404)
            return
        path = request.path.removeprefix("/api/contents/")
        parent, _, _ = path.rpartition("/")
        contents = self.server.fake.contents
        if parent and contents.get(parent, {}).get("type") != "directory":
            self._reply(404)
        elif request.body["type"] == "directory" and path in contents:
            self._reply(200 if contents[path]["type"] == "directory" else 400, {"path": path, "type": "directory"})
        elif request.body["type"] == "file" and request.body.get("format") != "base64":
            self._reply(400)
        else:
            if self.server.fake.exec_real:
                # Real execution uses the absolute scratch paths that job tests pass to the runtime.
                local = Path("/") / path
                if request.body["type"] == "directory":
                    local.mkdir(exist_ok=True)
                else:
                    local.write_bytes(base64.b64decode(request.body["content"]))
            contents[path] = request.body
            self._reply(201, {"path": path, "type": request.body["type"]})

    def _websocket(self, session: str) -> None:
        key = self.headers.get("Sec-WebSocket-Key")
        if self.headers.get("Upgrade", "").lower() != "websocket" or key is None:
            self._reply(400)
            return
        accept = hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode(), usedforsecurity=False)
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", base64.b64encode(accept.digest()).decode())
        self.end_headers()
        self.close_connection = True
        self.connection.settimeout(5)
        fake = self.server.fake
        fake.websocket_sessions.append(session)
        try:
            for message in fake.buffered.pop(session, []):
                self._send_frame(1, json.dumps(message).encode())
            self._kernel_loop(session)
        except (ConnectionError, TimeoutError):
            return

    def _kernel_loop(self, session: str) -> None:
        fake = self.server.fake
        while frame := self._read_frame():
            opcode, payload = frame
            if opcode == 8:
                self._send_frame(opcode, payload)
                return
            if opcode == 9:
                self._send_frame(10, payload)
                continue
            if opcode != 1:
                return
            request = json.loads(payload)
            kind = request["header"]["msg_type"]
            assert request["channel"] == "shell" and request["header"]["session"] == session
            fake.kernel_messages.append(kind)
            if kind == "kernel_info_request":
                messages = [_message(request, "kernel_info_reply", {"status": "ok"}, "shell")]
            elif kind == "execute_request":
                if fake.exec_real:
                    events = _execute_persistent(request, fake.kernel) if fake.kernel else _execute_real(request)
                    for message in events:
                        content = message["content"]
                        if fake.split_stdout and content.get("name") == "stdout":
                            line = content["text"]
                            for fragment in (line[:1], line[1:8], line[8:]):
                                if fragment:
                                    content["text"] = fragment
                                    self._send_frame(1, json.dumps(message).encode())
                        else:
                            self._send_frame(1, json.dumps(message).encode())
                    continue
                messages = _execute(request, fake.idle_first)
                if fake.drop_websocket:
                    fake.drop_websocket = False
                    fake.buffered[session] = messages[1:]
                    self._send_frame(1, json.dumps(messages[0]).encode())
                    return
            else:
                return
            for message in messages:
                self._send_frame(1, json.dumps(message).encode())

    def _read_frame(self) -> tuple[int, bytes] | None:
        # The fake only needs complete masked client text/control frames.
        header = self.rfile.read(2)
        if len(header) != 2:
            return None
        first, second = header
        assert first & 0x80 and second & 0x80
        length = second & 0x7F
        if length in (126, 127):
            length = int.from_bytes(self.rfile.read(2 if length == 126 else 8), "big")
        mask = self.rfile.read(4)
        data = self.rfile.read(length)
        return first & 0x0F, bytes(value ^ mask[index % 4] for index, value in enumerate(data))

    def _send_frame(self, opcode: int, data: bytes) -> None:
        if len(data) < 126:
            length = bytes([len(data)])
        elif len(data) < 65536:
            length = struct.pack("!BH", 126, len(data))
        else:
            length = struct.pack("!BQ", 127, len(data))
        self.wfile.write(bytes([0x80 | opcode]) + length + data)


def _message(request: dict[str, Any], kind: str, content: dict[str, Any], channel: str = "iopub") -> dict[str, Any]:
    return {"header": {"msg_type": kind}, "parent_header": request["header"], "content": content, "channel": channel}


def _execute_persistent(request: dict[str, Any], process: subprocess.Popen[str]) -> Iterator[dict[str, Any]]:
    assert process.stdin is not None and process.stdout is not None
    process.stdin.write(json.dumps(request["content"]["code"]) + "\n")
    process.stdin.flush()
    for line in process.stdout:
        event = json.loads(line)
        if "status" in event:
            yield from _execution_result(request, event["status"])
            return
        yield _message(request, "stream", event)


def _execute_real(request: dict[str, Any]) -> Iterator[dict[str, Any]]:
    output: SimpleQueue[tuple[str, str] | None] = SimpleQueue()

    def read_stream(name: str, stream: TextIO) -> None:
        for line in stream:
            output.put((name, line))
        output.put(None)

    with subprocess.Popen(
        [sys.executable, "-u", "-c", request["content"]["code"]],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    ) as process:
        assert process.stdout is not None and process.stderr is not None
        Thread(target=read_stream, args=("stdout", process.stdout), daemon=True).start()
        Thread(target=read_stream, args=("stderr", process.stderr), daemon=True).start()
        try:
            open_streams = 2
            while open_streams:
                item = output.get()
                if item is None:
                    open_streams -= 1
                else:
                    name, line = item
                    yield _message(request, "stream", {"name": name, "text": line})
            code = process.wait()
        finally:
            if process.poll() is None:
                process.kill()

    yield from _execution_result(request, code)


def _execution_result(request: dict[str, Any], code: int) -> Iterator[dict[str, Any]]:
    reply = {"status": "ok"}
    if code:
        error = {"ename": "SubprocessError", "evalue": f"Fake kernel exited with status {code}", "traceback": []}
        reply = {"status": "error", **error}
        yield _message(request, "error", error)
    yield _message(request, "execute_reply", reply, "shell")
    yield _message(request, "status", {"execution_state": "idle"})


def _execute(request: dict[str, Any], idle_first: bool) -> list[dict[str, Any]]:
    code = request["content"]["code"]
    if code == "SLEEP":
        return []
    reply = _message(request, "execute_reply", {"status": "ok"}, "shell")
    idle = _message(request, "status", {"execution_state": "idle"})
    if "RAISE" in code or code == "REPLY_ERROR":
        reply["content"] = {"status": "error", **_ERROR}
        output = [_message(request, "error", _ERROR)] if code != "REPLY_ERROR" else []
    elif code == "DISPLAY":
        output = [
            _message(request, "display_data", {"data": {"text/plain": "chart", "image/png": "YWJj"}}),
            _message(request, "execute_result", {"data": {"text/plain": "42", "application/json": {"result": 42}}}),
        ]
    elif code.startswith("print("):
        output = []
        for statement in ast.parse(code).body:
            if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
                continue
            call = statement.value
            text = " ".join(str(arg.value) if isinstance(arg, ast.Constant) else ast.unparse(arg) for arg in call.args)
            stderr = any(kw.arg == "file" and ast.unparse(kw.value) == "sys.stderr" for kw in call.keywords)
            output.append(_message(request, "stream", {"name": "stderr" if stderr else "stdout", "text": text + "\n"}))
    else:
        output = [_message(request, "stream", {"name": "stdout", "text": f"ran:{code}"})]
    return [*output, idle, reply] if idle_first else [reply, *output, idle]
