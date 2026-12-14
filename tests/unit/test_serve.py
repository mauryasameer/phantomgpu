import base64
import json
import os
import signal
import stat
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest
import requests

from phantomgpu import cli, jobs, serve
from phantomgpu.fit import FitResult
from phantomgpu.journal import Journal
from phantomgpu.providers.colab import ColabProvider, ColabRuntime
from tests.fakes.colab import FakeColab

MODEL = "test/example"
INTERNAL_KEY = "fake-internal-vllm-key"
LOCAL_KEY = "fake-local-relay-key"
JSON_RESPONSE = b'{ "choices": [{"message": {"content": "hello"}}] }\n'
SSE_FIRST = b'data: {"choices": [{"delta": {"content": "hello"}}]}\r\n\r\n'
SSE_LAST = b'data: {"choices": [{"delta": {"content": " world"}}]}\n\ndata: [DONE]\n\n'


@dataclass
class Upstream:
    port: int
    requests: list[tuple[str, bytes]]
    finish_stream: Event
    second_request: Event
    ready: bool = True
    launched: Path | None = None


@pytest.fixture
def upstream() -> Iterator[Upstream]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {INTERNAL_KEY}":
                self.send_error(401)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            ready = fake.ready and fake.launched is not None and fake.launched.exists()
            self.wfile.write(json.dumps({"data": [{"id": MODEL}] if ready else []}).encode())

        def do_POST(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {INTERNAL_KEY}":
                self.send_error(401)
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            fake.requests.append((self.path, body))
            if len(fake.requests) > 1:
                fake.second_request.set()
            self.send_response(200)
            if body == b'{"stream":true}':
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(SSE_FIRST)
                self.wfile.flush()
                if fake.finish_stream.wait(5):
                    with suppress(ConnectionError):
                        self.wfile.write(SSE_LAST)
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(JSON_RESPONSE)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        fake = Upstream(server.server_port, [], Event(), Event())
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield fake
        finally:
            fake.finish_stream.set()
            server.shutdown()
            thread.join()


@dataclass
class Harness:
    colab: FakeColab
    provider: ColabProvider
    journal: Journal
    endpoint: Path
    launch_args: Path

    def run(
        self, on_ready: Callable[[str, str], None], *, max_model_len: int | None = 4096, max_hours: float = 6,
    ) -> None:
        with pytest.raises(KeyboardInterrupt):
            serve.serve(
                self.provider.runtime("T4"), MODEL, port=0, max_model_len=max_model_len,
                max_hours=max_hours, on_ready=on_ready,
            )
        self.assert_clean()

    def assert_clean(self) -> None:
        assert self.journal.entries() == []
        assert not self.endpoint.exists()
        assert not self.colab.runtimes


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream: Upstream) -> Iterator[Harness]:
    home = tmp_path / "home"
    remote = tmp_path / "remote"
    commands = tmp_path / "bin"
    commands.mkdir()
    launched = tmp_path / "args.json"
    pidfile = tmp_path / "vllm-test.pid"
    upstream.launched = pidfile
    monkeypatch.setenv("PHANTOMGPU_HOME", str(home))
    monkeypatch.setenv("PATH", f"{commands}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(commands))
    monkeypatch.setattr(jobs, "REMOTE_ROOT", str(remote))
    monkeypatch.setattr(serve, "_VLLM_PORT", upstream.port)
    monkeypatch.setattr(serve.secrets, "token_urlsafe", lambda size: LOCAL_KEY)
    monkeypatch.setattr(serve, "fit", lambda *_: pytest.fail("fit called with explicit context length"))

    def command(name: str, source: str) -> None:
        script = commands / name
        script.write_text(f"#!{sys.executable}\n{source}")
        script.chmod(0o700)

    command("nvidia-smi", "import os\nprint(os.environ.get('TEST_GPU', 'NVIDIA T4, 15360, 7.5'))\n")
    (commands / "pip.py").write_text("import sys\nassert sys.argv[1:] == ['install', '-q', 'vllm']\n")
    (commands / "sitecustomize.py").write_text(
        f"import secrets\nsecrets.token_urlsafe = lambda size: {INTERNAL_KEY!r}\n",
    )
    command("vllm", f"""\
import json
import os
import sys
import time
from pathlib import Path

Path({str(launched)!r}).write_text(json.dumps(sys.argv[1:]))
assert os.environ["VLLM_API_KEY"] == {INTERNAL_KEY!r}
if os.environ.get("TEST_VLLM_FAIL"):
    print("omit-this-prefix" + "x" * 3100)
    print("CUDA out of memory " + os.environ["VLLM_API_KEY"])
    sys.exit(1)
Path({str(pidfile)!r}).write_text(str(os.getpid()))
time.sleep(30)
""")
    server = FakeColab(exec_real=True, persistent_kernel=True, split_stdout=True)
    server.start()
    try:
        with requests.Session() as session:
            journal = Journal()
            provider = ColabProvider(session, journal, api_base=server.api_base)
            monkeypatch.setattr(cli, "connect", lambda: provider)
            yield Harness(server, provider, journal, home / "endpoints.json", launched)
    finally:
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), signal.SIGTERM)
            except ProcessLookupError:
                pass
        server.stop()


def test_serve_appears_in_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    assert "serve" in capsys.readouterr().out


def test_routes_require_key_except_health(harness: Harness) -> None:
    def ready(url: str, key: str) -> None:
        root = url.removesuffix("/v1")
        assert root.startswith("http://127.0.0.1:")
        assert requests.get(root + "/health", timeout=2).json() == {"status": "ok"}
        assert requests.get(url + "/unknown", timeout=2).status_code == 404
        assert requests.put(url + "/unknown", timeout=2).status_code == 404
        assert requests.get(url + "/models", timeout=2).status_code == 401
        assert requests.get(url + "/models", headers={"Authorization": "Bearer wrong"}, timeout=2).status_code == 401
        assert requests.get(url + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=2).json() == {
            "data": [{"id": MODEL}],
        }
        entry = json.loads(harness.endpoint.read_bytes())
        assert entry == {
            "base_url": url, "model": MODEL, "runtime": harness.journal.entries()[0].name,
            "pid": os.getpid(), "started_at": entry["started_at"], "api_key": LOCAL_KEY,
        }
        assert stat.S_IMODE(harness.endpoint.stat().st_mode) == 0o600
        assert key == LOCAL_KEY
        raise KeyboardInterrupt

    harness.run(ready)


@pytest.mark.parametrize("path", ["/chat/completions", "/completions"])
@pytest.mark.parametrize("prefix", [b'{"prompt":"', b'\x00\xff\r\n'])
def test_nonstreaming_preserves_request_and_response_bytes(
    harness: Harness, upstream: Upstream, monkeypatch: pytest.MonkeyPatch, path: str, prefix: bytes,
) -> None:
    # The chat case also exceeds a subprocess argv limit by several megabytes.
    size = 5 * 1024 * 1024 if path == "/chat/completions" else 1024 * 1024
    literal = ('\\\"雪' * 4).encode()
    marker = b"unencoded prompt marker"
    body = prefix + literal + marker + b"x" * (size - len(prefix) - len(literal) - len(marker) - 2) + b'"}'
    codes = []
    run = ColabRuntime.run

    def record_request(runtime: ColabRuntime, code: str, *, timeout: float = 3600):
        if "__PGPU_CHUNK__=" in code:
            codes.append(code)
        return run(runtime, code, timeout=timeout)

    monkeypatch.setattr(ColabRuntime, "run", record_request)

    def ready(url: str, key: str) -> None:
        response = requests.post(url + path, headers={"Authorization": f"Bearer {key}"}, data=body, timeout=8)
        assert response.status_code == 200
        assert response.content == JSON_RESPONSE
        assert upstream.requests == [("/v1" + path, body)]
        assert len(codes) == 1
        assert marker.decode() not in codes[0]
        assert base64.b64encode(body).decode("ascii") in codes[0]
        raise KeyboardInterrupt

    harness.run(ready)


def _stream(url: str, key: str) -> HTTPConnection:
    connection = HTTPConnection(url.removeprefix("http://").removesuffix("/v1"), timeout=3)
    connection.request("POST", "/v1/chat/completions", b'{"stream":true}', {"Authorization": f"Bearer {key}"})
    return connection


def test_sse_arrives_before_completion_across_split_stdout(harness: Harness, upstream: Upstream) -> None:
    def ready(url: str, key: str) -> None:
        connection = _stream(url, key)
        try:
            with connection.getresponse() as response:
                assert response.getheader("Content-Type") == "text/event-stream"
                assert response.read(len(SSE_FIRST)) == SSE_FIRST
                assert not upstream.finish_stream.is_set()
                upstream.finish_stream.set()
                assert response.read() == SSE_LAST
        finally:
            connection.close()
        raise KeyboardInterrupt

    harness.run(ready)


@pytest.mark.parametrize("lock_expires", [False, True])
def test_concurrent_requests_queue_or_return_busy(
    harness: Harness, upstream: Upstream, monkeypatch: pytest.MonkeyPatch, lock_expires: bool,
) -> None:
    if lock_expires:
        monkeypatch.setattr(serve, "_LOCK_TIMEOUT_S", 0.05)

    def ready(url: str, key: str) -> None:
        connection = _stream(url, key)
        try:
            with connection.getresponse() as stream, ThreadPoolExecutor(1) as pool:
                assert stream.read(len(SSE_FIRST)) == SSE_FIRST
                second = pool.submit(
                    requests.post, url + "/completions",
                    headers={"Authorization": f"Bearer {key}"}, data=b"{}", timeout=3,
                )
                assert not upstream.second_request.wait(0.1)
                if lock_expires:
                    response = second.result(timeout=2)
                    assert response.status_code == 503
                    assert response.json() == {"error": {"message": "relay busy"}}
                else:
                    assert not second.done()
                upstream.finish_stream.set()
                assert stream.read() == SSE_LAST
                if not lock_expires:
                    assert second.result(timeout=2).content == JSON_RESPONSE
                assert len(upstream.requests) == (1 if lock_expires else 2)
        finally:
            connection.close()
        raise KeyboardInterrupt

    harness.run(ready)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_signal_during_stream_interrupts_kernel_and_cleans_up(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sig: signal.Signals,
) -> None:
    real_serve = serve.serve
    streams = []

    def serve_with_signal(*args: object, on_ready: Callable[[str, str], None], **kwargs: object) -> None:
        def ready(url: str, key: str) -> None:
            on_ready(url, key)
            connection = _stream(url, key)
            response = connection.getresponse()
            streams.append((connection, response))
            assert response.read(len(SSE_FIRST)) == SSE_FIRST
            signal.raise_signal(sig)

        real_serve(*args, on_ready=ready, **kwargs)

    monkeypatch.setattr(serve, "serve", serve_with_signal)
    try:
        assert cli.main(["serve", MODEL, "--gpu", "t4", "--port", "0", "--max-model-len", "4096"]) == 130
        calls = harness.colab.calls
        interruption = calls.index(("POST", "/api/kernels/fake-kernel/interrupt"))
        assert any(method == "DELETE" for method, _ in calls[interruption + 1:])
        assert streams[0][1].read() == b""
        harness.assert_clean()
        captured = capsys.readouterr()
        assert captured.out.splitlines().count(f"export PHANTOMGPU_API_KEY={LOCAL_KEY}") == 1
        assert (captured.out + captured.err).count(LOCAL_KEY) == 1
        assert INTERNAL_KEY not in captured.out + captured.err
    finally:
        for connection, response in streams:
            response.close()
            connection.close()


def test_vllm_start_failure_reports_log_tail_and_deletes_runtime(
    harness: Harness, upstream: Upstream, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    upstream.ready = False
    monkeypatch.setenv("TEST_VLLM_FAIL", "1")
    assert cli.main(["serve", MODEL, "--gpu", "t4", "--max-model-len", "4096"]) == 5
    captured = capsys.readouterr()
    assert "CUDA out of memory" in captured.err
    assert "omit-this-prefix" not in captured.err
    assert INTERNAL_KEY not in captured.out + captured.err
    harness.assert_clean()


def test_readiness_deadline_requires_the_requested_model(
    harness: Harness, upstream: Upstream, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    upstream.ready = False
    monkeypatch.setattr(serve, "_READY_TIMEOUT_S", 0.25)
    assert cli.main(["serve", MODEL, "--gpu", "t4", "--max-model-len", "4096"]) == 5
    assert "vLLM failed to become ready" in capsys.readouterr().err
    harness.assert_clean()


def test_fit_rejects_model_with_gpu_name_and_larger_gpu_suggestion(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:

    def no_fit(model: str, gpu_gb: float) -> FitResult:
        assert model == MODEL
        assert 15 < gpu_gb < 17
        return FitResult(100, 1000, None)

    monkeypatch.setattr(serve, "fit", no_fit)
    assert cli.main(["serve", MODEL, "--gpu", "t4"]) == 4
    message = capsys.readouterr().err
    assert "T4" in message and "larger GPU" in message
    assert not harness.launch_args.exists()
    harness.assert_clean()


@pytest.mark.parametrize(("capability", "dtype"), [("7.5", "half"), ("8.0", "auto")])
def test_vllm_launch_uses_fit_context_and_gpu_dtype(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, upstream: Upstream, capability: str, dtype: str,
) -> None:
    monkeypatch.setenv("TEST_GPU", f"NVIDIA T4, 15360, {capability}")
    monkeypatch.setattr(serve, "fit", lambda *_: FitResult(2, 1000, 2048))

    def ready(url: str, key: str) -> None:
        assert json.loads(harness.launch_args.read_bytes()) == [
            "serve", MODEL, "--host", "127.0.0.1", "--port", str(upstream.port),
            "--dtype", dtype, "--max-model-len", "2048", "--gpu-memory-utilization", "0.90",
        ]
        raise KeyboardInterrupt

    harness.run(ready, max_model_len=None)
