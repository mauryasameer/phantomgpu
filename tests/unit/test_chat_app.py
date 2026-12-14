import json
from collections.abc import Iterator
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import chat_app
import pytest
from chat_app import ComputeMeter, Handler

CHAT_REQUEST = json.dumps({
    "backend": "Colab GPU",
    "model": "test-model",
    "messages": [{"role": "user", "content": "Hello"}],
}).encode()
CHAT_STREAM = b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\ndata: [DONE]\n\n'


@contextmanager
def running_server(handler: type[BaseHTTPRequestHandler]) -> Iterator[ThreadingHTTPServer]:
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def upstream_url(request: pytest.FixtureRequest) -> Iterator[str]:
    malformed_models = getattr(request, "param", b"{}")

    class FakeUpstream(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                payload = b'{"data":[{"id":"test-model"}]}'
            elif self.path == "/broken/v1/models":
                payload = malformed_models
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("stream") is not True:
                self.send_error(400)
                return
            if body.get("model") == "served-model" and self.headers.get("Authorization") != "Bearer fake-test-key":
                self.send_error(401)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(CHAT_STREAM)

    with running_server(FakeUpstream) as server:
        yield f"http://127.0.0.1:{server.server_port}"


@pytest.fixture
def chat_server(upstream_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[ThreadingHTTPServer]:
    monkeypatch.setenv("COLAB_BASE_URL", f"{upstream_url}/v1")
    monkeypatch.setenv("COLAB_API_KEY", "")
    monkeypatch.setenv("LOCAL_BASE_URL", "")
    monkeypatch.setenv("LOCAL_API_KEY", "")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with running_server(Handler) as server:
        yield server


def request_chat(
    server: ThreadingHTTPServer,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, HTTPMessage, bytes]:
    with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as conn:
        conn.request(method, path, body=body, headers=headers or {})
        with conn.getresponse() as response:
            return response.status, response.headers, response.read()


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [("GET", "/", None), ("HEAD", "/", None), ("POST", "/api/chat", CHAT_REQUEST)],
    ids=["get", "head", "post"],
)
def test_rejects_wrong_host(chat_server: ThreadingHTTPServer, method: str, path: str, body: bytes | None) -> None:
    status, _, _ = request_chat(
        chat_server,
        method,
        path,
        headers={"Host": f"example.invalid:{chat_server.server_port}", "Content-Type": "application/json"},
        body=body,
    )

    assert status == 403


@pytest.mark.parametrize("headers", [{}, {"Content-Type": "text/plain"}])
def test_chat_requires_json(chat_server: ThreadingHTTPServer, headers: dict[str, str]) -> None:
    status, _, _ = request_chat(chat_server, "POST", "/api/chat", headers=headers, body=CHAT_REQUEST)

    assert status == 415


def test_chat_rejects_foreign_origin(chat_server: ThreadingHTTPServer) -> None:
    status, _, _ = request_chat(
        chat_server,
        "POST",
        "/api/chat",
        headers={"Content-Type": "application/json", "Origin": "https://example.invalid"},
        body=CHAT_REQUEST,
    )

    assert status == 403


@pytest.mark.parametrize("hostname", ["127.0.0.1", "localhost"])
def test_chat_relays_upstream_sse(chat_server: ThreadingHTTPServer, hostname: str) -> None:
    host = f"{hostname}:{chat_server.server_port}"
    status, headers, body = request_chat(
        chat_server,
        "POST",
        "/api/chat",
        headers={"Host": host, "Origin": f"http://{host}", "Content-Type": "application/json; charset=utf-8"},
        body=CHAT_REQUEST,
    )

    assert status == 200
    assert headers.get_content_type() == "text/event-stream"
    assert body == CHAT_STREAM


@pytest.fixture
def serve_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream_url: str) -> Path:
    monkeypatch.setattr(chat_app, "HERE", tmp_path)
    monkeypatch.setenv("PHANTOMGPU_HOME", str(tmp_path))
    endpoint = tmp_path / "endpoints.json"
    endpoint.write_text(json.dumps({
        "base_url": f"{upstream_url}/v1",
        "model": "served-model",
        "runtime": "runtimes/fake",
        "pid": 123,
        "started_at": 1_000,
        "api_key": "fake-test-key",
    }), encoding="utf-8")
    return endpoint


def test_discovers_serve_model(
    chat_server: ThreadingHTTPServer, serve_endpoint: Path, monkeypatch: pytest.MonkeyPatch, upstream_url: str
) -> None:
    monkeypatch.delenv("COLAB_BASE_URL")

    status, _, body = request_chat(chat_server, "GET", "/api/models")

    assert status == 200
    assert json.loads(body) == {"backends": [{
        "name": "Colab GPU (phantomgpu serve)",
        "host": upstream_url.removeprefix("http://"),
        "models": ["served-model"],
    }]}

    serve_endpoint.unlink()
    status, _, body = request_chat(chat_server, "GET", "/api/models")

    assert status == 200
    assert json.loads(body) == {"backends": []}


def test_chat_uses_serve_credentials(
    chat_server: ThreadingHTTPServer,
    serve_endpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("COLAB_BASE_URL")
    caplog.set_level("INFO", logger="chat_app")
    payload = json.loads(CHAT_REQUEST)
    payload.update(backend="Colab GPU (phantomgpu serve)", model="served-model")

    status, _, body = request_chat(
        chat_server,
        "POST",
        "/api/chat",
        headers={"Content-Type": "application/json"},
        body=json.dumps(payload).encode(),
    )

    assert status == 200
    assert body == CHAT_STREAM
    assert "fake-test-key" not in caplog.text


@pytest.mark.parametrize("source", ["environment", "dotenv"])
def test_explicit_colab_url_takes_precedence(
    chat_server: ThreadingHTTPServer,
    serve_endpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
    upstream_url: str,
    source: str,
) -> None:
    if source == "dotenv":
        monkeypatch.delenv("COLAB_BASE_URL")
        (serve_endpoint.parent / ".env").write_text(f"COLAB_BASE_URL={upstream_url}/v1\n", encoding="utf-8")

    status, _, body = request_chat(chat_server, "GET", "/api/models")

    assert status == 200
    assert json.loads(body) == {"backends": [{
        "name": "Colab GPU",
        "host": upstream_url.removeprefix("http://"),
        "models": ["test-model"],
    }]}


@pytest.mark.parametrize(
    "upstream_url",
    [b"not JSON", b"{}", b'{"data":[{}]}', b'{"data":null}'],
    ids=["bad-json", "missing-data", "missing-id", "null-data"],
    indirect=True,
)
def test_malformed_models_only_fail_one_backend(
    chat_server: ThreadingHTTPServer, upstream_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLAB_BASE_URL", f"{upstream_url}/broken/v1")
    monkeypatch.setenv("LOCAL_BASE_URL", f"{upstream_url}/v1")

    status, _, body = request_chat(chat_server, "GET", "/api/models")

    assert status == 200
    backends = {entry["name"]: entry for entry in json.loads(body)["backends"]}
    assert backends["Colab GPU"]["error"]
    assert backends["Colab GPU"]["models"] == []
    assert backends["Local"]["models"] == ["test-model"]
    assert "error" not in backends["Local"]


def test_compute_meter_rejects_nonnumeric_monthly_units(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLAB_BASE_URL", "")
    monkeypatch.setenv("COLAB_UNITS_BALANCE", "20")
    monkeypatch.setenv("COLAB_UNITS_PER_HOUR", "2")
    monkeypatch.setenv("COLAB_UNITS_MONTHLY", "invalid")

    assert ComputeMeter().tick() == {"configured": False}
