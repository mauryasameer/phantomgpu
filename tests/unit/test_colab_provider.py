import json
import os
import ssl
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
import requests

import phantomgpu
from phantomgpu import ColabDevice, ExecutionEvent, ExecutionTimeout, GPUUnavailable, PhantomGPUError, RemoteError
from phantomgpu.journal import Journal
from phantomgpu.providers import colab
from tests.fakes.colab import ACTIVE_RUNTIME_ERROR, FakeColab


@pytest.fixture
def fake() -> Iterator[FakeColab]:
    server = FakeColab()
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def journal(tmp_path: Path) -> Journal:
    return Journal(tmp_path / "runtimes.json")


@pytest.fixture
def provider(fake: FakeColab, journal: Journal, monkeypatch: pytest.MonkeyPatch) -> Iterator[colab.ColabProvider]:
    monkeypatch.setattr(colab, "sleep", lambda seconds: None)
    with requests.Session() as session:
        yield colab.ColabProvider(session, journal, api_base=fake.api_base)


def test_accelerators_lists_eligible_gpus(provider: colab.ColabProvider) -> None:
    assert provider.accelerators() == ["T4", "L4", "A100", "G4"]


def test_create_journals_before_post_and_deletes_on_exit(
    provider: colab.ColabProvider, fake: FakeColab, journal: Journal
) -> None:
    entries_at_post = []
    fake.on_create = lambda: entries_at_post.extend(journal.entries())
    fake.pending_waits = 1

    with provider.runtime("T4", shape="SHAPE_HIGHMEM", mode="detached") as runtime:
        [entry] = journal.entries()
        assert entry.name == runtime.name
        assert entry.operation == "operations/1"
        assert provider.list_runtimes() == [runtime.name]

    [pending] = entries_at_post
    [post] = [request for request in fake.requests if request.method == "POST"]
    assert UUID(pending.request_id).version == 4
    assert post.query == {"requestId": [pending.request_id]}
    assert post.body == {"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}}
    assert (pending.name, pending.operation, pending.mode, pending.pid) == (None, None, "detached", os.getpid())
    waits = [request.query for request in fake.requests if request.path == "/v1/operations/1:wait"]
    assert waits == [{"timeout": ["60s"]}] * 2
    assert ("DELETE", f"/v1beta/{runtime.name}") in fake.calls
    assert journal.entries() == []


def test_ineligible_accelerator_raises_with_eligible_list(
    provider: colab.ColabProvider, fake: FakeColab, journal: Journal
) -> None:
    with pytest.raises(GPUUnavailable, match="H100 is not available on your plan; available: T4, L4, A100, G4"):
        provider.runtime("H100")
    assert journal.entries() == []
    assert fake.calls == [("GET", "/v1beta/runtimespecs")]


@pytest.mark.parametrize("status", [429, 503])
def test_create_429_raises_gpu_unavailable_and_clears_journal(
    provider: colab.ColabProvider, fake: FakeColab, journal: Journal, status: int
) -> None:
    # A RESOURCE_EXHAUSTED body also takes precedence over a retryable HTTP status.
    fake.create_failures = [(status, "RESOURCE_EXHAUSTED")] * 2
    with pytest.raises(GPUUnavailable, match="T4.*available: T4, L4, A100, G4"):
        provider.runtime("T4")
    assert fake.calls.count(("POST", "/v1beta/runtimes")) == 1
    assert journal.entries() == []


@pytest.mark.parametrize("source", ["operation", "create-http", "wait-http"])
def test_active_runtime_limit_raises_gpu_unavailable_and_clears_pending_entry(
    provider: colab.ColabProvider, fake: FakeColab, journal: Journal, source: str
) -> None:
    fake.runtimes["runtimes/active"] = {"name": "runtimes/active"}
    if source == "create-http":
        fake.create_failures = [(503, {**ACTIVE_RUNTIME_ERROR, "status": "RESOURCE_EXHAUSTED"})]
    else:
        fake.operation_error = ACTIVE_RUNTIME_ERROR
        if source == "wait-http":
            fake.operation_http_status = 503

    with pytest.raises(GPUUnavailable) as caught:
        provider.runtime("T4")

    assert str(caught.value) == (
        "Colab allows only one active runtime on this plan, and one is already running. "
        "See `phantomgpu ps`; stop it with `phantomgpu rm NAME`."
    )
    assert journal.entries() == []
    assert fake.calls.count(("POST", "/v1beta/runtimes")) == 1
    assert fake.calls.count(("GET", "/v1/operations/1:wait")) == (0 if source == "create-http" else 1)
    assert not any(method == "DELETE" for method, _ in fake.calls)
    assert provider.list_runtimes() == ["runtimes/active"]


def test_generic_operation_error_includes_colab_message(
    provider: colab.ColabProvider, fake: FakeColab, journal: Journal
) -> None:
    fake.operation_error = {"code": 9, "message": "CreateAssignment: GPU initialization failed"}

    with pytest.raises(PhantomGPUError, match="CreateAssignment: GPU initialization failed") as caught:
        provider.runtime("T4")

    assert type(caught.value) is PhantomGPUError
    assert journal.entries() == []


def test_operation_error_redacts_credentials(provider: colab.ColabProvider, fake: FakeColab) -> None:
    sent_token = "fake-sent-oauth-value"
    proxy_token = "fake-proxy-value"
    refresh_token = "fake-refresh-value"
    client_secret = "fake-client-secret-value"
    provider._session.headers["Authorization"] = f"Bearer {sent_token}"
    fake.operation_error = {
        "code": 9,
        "message": (
            f"CreateAssignment: rejected {sent_token}, X-Colab-Runtime-Proxy-Token: {proxy_token}, "
            f"refresh_token={refresh_token}, 'client_secret': '{client_secret}'"
        ),
    }

    with pytest.raises(PhantomGPUError, match="CreateAssignment: rejected") as caught:
        provider.runtime("T4")

    message = str(caught.value)
    assert "[redacted]" in message
    credentials_leaked = any(value in message for value in (sent_token, proxy_token, refresh_token, client_secret))
    assert not credentials_leaked


@pytest.mark.parametrize("interrupt_at", ["create", "wait"])
def test_interrupt_during_create_deletes_runtime(fake: FakeColab, journal: Journal, interrupt_at: str) -> None:
    fake.pending_waits = 5

    def interrupt(response: requests.Response, **kwargs: object) -> None:
        if response.request.method == "POST" and interrupt_at == "create":
            raise KeyboardInterrupt
        if ":wait" in response.url and interrupt_at == "wait":
            assert journal.entries()[0].operation == "operations/1"
            raise KeyboardInterrupt

    with requests.Session() as session:
        session.hooks["response"].append(interrupt)
        provider = colab.ColabProvider(session, journal, api_base=fake.api_base)
        with pytest.raises(KeyboardInterrupt):
            provider.runtime("T4")
        assert provider.list_runtimes() == []

    assert (("GET", "/v1/operations/1") in fake.calls) == (interrupt_at == "wait")
    assert ("DELETE", "/v1beta/runtimes/1") in fake.calls
    assert journal.entries() == []


@pytest.mark.parametrize("runtime_in_response", [False, True])
def test_creation_cleanup_resolves_name_without_operation_metadata(
    fake: FakeColab, journal: Journal, runtime_in_response: bool
) -> None:
    def interrupt_and_replace_details(response: requests.Response, **kwargs: object) -> None:
        if response.url.endswith("/v1/operations/1:wait?timeout=60s"):
            raise KeyboardInterrupt
        if response.url.endswith("/v1/operations/1"):
            details = {"name": "operations/1", "metadata": None, "done": runtime_in_response}
            result = {"name": "runtimes/1"} if runtime_in_response else None
            response._content = json.dumps({**details, "response": result}).encode()

    with requests.Session() as session:
        session.hooks["response"].append(interrupt_and_replace_details)
        provider = colab.ColabProvider(session, journal, api_base=fake.api_base)
        with pytest.raises(KeyboardInterrupt):
            provider.runtime("T4")

    assert fake.calls.count(("GET", "/v1beta/runtimes")) == (1 if runtime_in_response else 2)
    assert ("DELETE", "/v1beta/runtimes/1") in fake.calls
    assert journal.entries() == []


def test_creation_cleanup_records_name_before_interrupted_delete(fake: FakeColab, journal: Journal) -> None:
    with requests.Session() as session:
        request = session.request

        def interrupt(method: str, url: str, **kwargs: object) -> requests.Response:
            if url.endswith("/v1/operations/1:wait"):
                raise KeyboardInterrupt("wait interrupted")
            if method == "DELETE":
                raise KeyboardInterrupt("delete interrupted")
            return request(method, url, **kwargs)

        session.request = interrupt
        provider = colab.ColabProvider(session, journal, api_base=fake.api_base)
        with pytest.raises(KeyboardInterrupt, match="delete interrupted"):
            provider.runtime("T4")

    [entry] = journal.entries()
    assert entry.name == "runtimes/1"
    assert entry.name in fake.runtimes


def test_interrupt_before_create_response_preserves_ambiguous_journal(
    fake: FakeColab, journal: Journal, caplog: pytest.LogCaptureFixture
) -> None:
    def interrupt(response: requests.Response, **kwargs: object) -> None:
        if response.request.method == "POST":
            # A concurrent creator allocated another runtime after our snapshot.
            fake.runtimes["runtimes/concurrent"] = fake.runtimes["runtimes/1"].copy()
            raise KeyboardInterrupt

    with requests.Session() as session:
        session.hooks["response"].append(interrupt)
        provider = colab.ColabProvider(session, journal, api_base=fake.api_base)
        with pytest.raises(KeyboardInterrupt):
            provider.runtime("T4")

    [entry] = journal.entries()
    assert entry.request_id in caplog.text
    assert "rm --orphans" in caplog.text
    assert not any(method == "DELETE" for method, _ in fake.calls)


def test_failed_name_write_still_deletes_runtime(
    provider: colab.ColabProvider, journal: Journal, monkeypatch: pytest.MonkeyPatch
) -> None:
    update = journal.update

    def fail_name_update(request_id: str, **fields: str) -> None:
        if "name" in fields:
            raise OSError("journal write failed")
        update(request_id, **fields)

    monkeypatch.setattr(journal, "update", fail_name_update)
    with pytest.raises(OSError, match="journal write failed"):
        provider.runtime("T4")

    assert provider.list_runtimes() == []
    assert journal.entries() == []


def test_run_streams_stdout_and_stderr_separately(provider: colab.ColabProvider) -> None:
    with provider.runtime("T4") as runtime:
        events = list(runtime.run('print("hello"); print("problem", file=sys.stderr)', timeout=2))
    assert events == [ExecutionEvent("stdout", {"text": "hello\n"}), ExecutionEvent("stderr", {"text": "problem\n"})]


def test_run_error_raises_remote_error_with_traceback(provider: colab.ColabProvider) -> None:
    with provider.runtime("T4") as runtime:
        events = runtime.run("RAISE", timeout=2)
        error_event = next(events)
        assert error_event.kind == "error"
        assert error_event.content == {"ename": "ValueError", "evalue": "fake error", "traceback": ["fake traceback"]}
        with pytest.raises(RemoteError, match="ValueError: fake error") as caught:
            next(events)
        assert caught.value.traceback == ["fake traceback"]


def test_run_timeout_interrupts_kernel(provider: colab.ColabProvider, fake: FakeColab) -> None:
    with provider.runtime("T4") as runtime:
        with pytest.raises(ExecutionTimeout):
            list(runtime.run("SLEEP", timeout=1))
        assert ("POST", "/api/kernels/fake-kernel/interrupt") in fake.calls
        assert list(runtime.run("after timeout", timeout=2)) == [
            ExecutionEvent("stdout", {"text": "ran:after timeout"})
        ]


@pytest.mark.parametrize("remaining", [299, 300, 301])
def test_valid_proxy_token_refresh_window(
    provider: colab.ColabProvider, fake: FakeColab, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, remaining: int
) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"data")
    with provider.runtime("T4") as runtime:
        info = fake.runtimes[runtime.name]["connectionInfo"]
        expires = datetime.fromisoformat(info["expireTime"].replace("Z", "+00:00")).timestamp()
        token_is_valid = fake.valid_token(info["token"])
        assert token_is_valid
        monkeypatch.setattr(colab, "time", lambda: expires - remaining)
        start = len(fake.calls)

        runtime.upload(source, "/data")

        refreshes = [("GET", f"/v1beta/{runtime.name}")] if remaining < 300 else []
        assert fake.calls[start:] == [*refreshes, ("PUT", "/api/contents/data")]


@pytest.mark.parametrize("digits", range(10))
def test_expire_time_accepts_up_to_nine_fractional_digits(
    provider: colab.ColabProvider, fake: FakeColab, monkeypatch: pytest.MonkeyPatch, digits: int
) -> None:
    fraction = f".{'123456789'[:digits]}" if digits else ""
    with provider.runtime("T4") as runtime:
        runtime._connection_info["expireTime"] = f"2026-12-13T15:00:00{fraction}Z"
        whole_second = datetime.fromisoformat("2026-12-13T15:00:00+00:00").timestamp()
        offset = float(f"0.{('123456'[:digits] or '0')}")
        monkeypatch.setattr(colab, "time", lambda: whole_second + offset - 300)

        runtime.connection()

        assert ("GET", f"/v1beta/{runtime.name}") not in fake.calls
        monkeypatch.setattr(colab, "time", lambda: whole_second + offset - 299.999)
        runtime.connection()
        assert fake.calls.count(("GET", f"/v1beta/{runtime.name}")) == 1


@pytest.mark.parametrize("on_websocket", [False, True])
def test_runtime_auth_rejection_refreshes_once(
    provider: colab.ColabProvider, fake: FakeColab, on_websocket: bool
) -> None:
    with provider.runtime("T4") as runtime:
        rejected_token = fake.runtimes[runtime.name]["connectionInfo"]["token"]
        if on_websocket:
            fake.reject_websocket_once = True
        else:
            fake.reject_rest_once = True
        assert list(runtime.run("ok", timeout=2)) == [ExecutionEvent("stdout", {"text": "ran:ok"})]
        rejected_token_is_valid = fake.valid_token(rejected_token)
        assert not rejected_token_is_valid
        assert fake.calls.count(("GET", f"/v1beta/{runtime.name}")) == 1


@pytest.mark.parametrize("on_websocket", [False, True])
def test_persistent_auth_rejection_stops_after_one_refresh(
    provider: colab.ColabProvider, fake: FakeColab, monkeypatch: pytest.MonkeyPatch, on_websocket: bool
) -> None:
    issue_token = fake.issue_token

    def issue_rejected_token(name: str) -> None:
        issue_token(name)
        if on_websocket:
            fake.reject_websocket_once = True
        else:
            fake.reject_rest_once = True

    monkeypatch.setattr(fake, "issue_token", issue_rejected_token)
    status = 403 if on_websocket else 401
    endpoint = ("GET", "/api/kernels/fake-kernel/channels") if on_websocket else ("POST", "/api/kernels")
    with provider.runtime("T4") as runtime:
        with pytest.raises(PhantomGPUError, match=rf"HTTP {status}"):
            list(runtime.run("ok", timeout=2))
        refresh = ("GET", f"/v1beta/{runtime.name}")
        assert [call for call in fake.calls if call in {endpoint, refresh}] == [endpoint, refresh, endpoint]


def test_websocket_without_origin_and_with_client_agent(provider: colab.ColabProvider, fake: FakeColab) -> None:
    with provider.runtime("T4") as runtime:
        assert ("POST", "/api/kernels") not in fake.calls
        assert list(runtime.run("ok", timeout=2)) == [ExecutionEvent("stdout", {"text": "ran:ok"})]
    assert fake.websocket_headers == [("phantomgpu", False)]
    assert fake.kernel_messages == ["kernel_info_request", "execute_request"]


@pytest.mark.parametrize("tls_eof", [False, True])
def test_reconnect_once_on_dropped_socket(
    provider: colab.ColabProvider, fake: FakeColab, monkeypatch: pytest.MonkeyPatch, tls_eof: bool
) -> None:
    if tls_eof:
        recv = colab.websocket.WebSocket.recv

        def recv_with_tls_eof(socket: colab.websocket.WebSocket) -> str | bytes:
            try:
                return recv(socket)
            except colab.websocket.WebSocketConnectionClosedException:
                raise ssl.SSLEOFError("TLS connection ended without close_notify") from None

        monkeypatch.setattr(colab.websocket.WebSocket, "recv", recv_with_tls_eof)

    fake.drop_websocket = True
    with provider.runtime("T4") as runtime:
        events = list(runtime.run("print('hello')", timeout=2))
        assert fake.calls.count(("GET", f"/v1beta/{runtime.name}")) == 1
    assert events == [ExecutionEvent("stdout", {"text": "hello\n"})]
    first_session, second_session = fake.websocket_sessions
    assert UUID(first_session) == UUID(second_session)
    assert fake.kernel_messages.count("execute_request") == 1


def test_next_run_executes_after_idle_socket_half_closes(
    provider: colab.ColabProvider, fake: FakeColab, monkeypatch: pytest.MonkeyPatch
) -> None:
    def recv_eof() -> str:
        raise colab.websocket.WebSocketConnectionClosedException()

    with provider.runtime("T4") as runtime:
        assert list(runtime.run("first", timeout=2)) == [ExecutionEvent("stdout", {"text": "ran:first"})]
        socket = runtime._socket
        assert socket is not None
        # The local send buffer still accepts a write after the peer closes its end of the connection.
        monkeypatch.setattr(socket, "send", len)
        monkeypatch.setattr(socket, "recv", recv_eof)
        assert list(runtime.run("second", timeout=1)) == [ExecutionEvent("stdout", {"text": "ran:second"})]

    assert fake.kernel_messages.count("execute_request") == 2
    assert fake.calls.count(("POST", "/api/kernels")) == 1
    first_session, second_session = fake.websocket_sessions
    assert first_session == second_session


def test_upload_download_roundtrip_bytes_exact(provider: colab.ColabProvider, tmp_path: Path) -> None:
    source, destination = tmp_path / "source", tmp_path / "destination"
    data = os.urandom(1_000_000)
    source.write_bytes(data)

    with provider.runtime("T4") as runtime:
        runtime.upload(source, "/data #?.bin")
        runtime.download("/data #?.bin", destination)

    assert destination.read_bytes() == data


def test_download_creates_missing_parent_dirs(provider: colab.ColabProvider, tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "nested" / "dir" / "out.bin"
    source.write_bytes(b"nested payload")

    with provider.runtime("T4") as runtime:
        runtime.upload(source, "/content/out.bin")
        runtime.download("/content/out.bin", destination)

    assert destination.read_bytes() == b"nested payload"


def test_upload_over_100mb_rejected(
    provider: colab.ColabProvider, fake: FakeColab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "large.bin"
    source.touch()
    original_stat = Path.stat

    def stat(path: Path, **kwargs: object) -> os.stat_result | SimpleNamespace:
        return SimpleNamespace(st_size=104_857_601) if path == source else original_stat(path, **kwargs)

    with provider.runtime("T4") as runtime:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "stat", stat)
            with pytest.raises(ValueError, match="pull large data inside the runtime"):
                runtime.upload(source, "/out/large.bin")

    assert not any(path.startswith("/api/contents") for _, path in fake.calls)


def test_retries_5xx_then_succeeds_and_create_reuses_request_id(
    provider: colab.ColabProvider, fake: FakeColab, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(colab, "sleep", sleeps.append)
    fake.create_failures = [(503, "UNAVAILABLE")] * 2
    fake.retry_after = "4"
    with provider.runtime("T4"):
        pass
    ids = [request.query["requestId"][0] for request in fake.requests if request.method == "POST"]
    assert len(ids) == 3 and len(set(ids)) == 1
    assert sleeps == [4, 4]


@pytest.mark.parametrize("failure", ["429", "connection"])
def test_non_create_request_retries_with_exponential_backoff(
    provider: colab.ColabProvider, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    request = provider._session.request
    sleeps: list[float] = []
    attempts = 0

    def fail_then_succeed(method: str, url: str, **kwargs: object) -> requests.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 5:
            return request(method, url, **kwargs)
        if failure == "connection":
            raise requests.ConnectionError
        response = requests.Response()
        response.status_code = 429
        response.request = requests.Request(method, url).prepare()
        return response

    def jitter(low: float, high: float) -> float:
        assert (low, high) == (0, 1)
        return 0.5

    monkeypatch.setattr(provider._session, "request", fail_then_succeed)
    monkeypatch.setattr(colab.random, "uniform", jitter)
    monkeypatch.setattr(colab, "sleep", sleeps.append)

    assert provider.list_runtimes() == []
    assert attempts == 5
    assert sleeps == [1.5, 2.5, 4.5, 8.5]


def test_connection_errors_stop_after_five_attempts(
    provider: colab.ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0

    def fail(*args: object, **kwargs: object) -> requests.Response:
        nonlocal attempts
        attempts += 1
        raise requests.ConnectionError

    monkeypatch.setattr(provider._session, "request", fail)

    with pytest.raises(PhantomGPUError, match="failed after 5 attempts"):
        provider.list_runtimes()
    assert attempts == 5


def test_exponential_backoff_caps_base_at_30_seconds() -> None:
    assert 30 <= colab._retry_after(None, 6) <= 31


def test_display_data_and_execute_result_keep_mime_bundle(provider: colab.ColabProvider) -> None:
    with provider.runtime("T4") as runtime:
        events = list(runtime.run("DISPLAY", timeout=2))
    assert events == [
        ExecutionEvent("display_data", {"text/plain": "chart", "image/png": "YWJj"}),
        ExecutionEvent("execute_result", {"text/plain": "42", "application/json": {"result": 42}}),
    ]


def test_completion_when_idle_arrives_before_execute_reply(provider: colab.ColabProvider, fake: FakeColab) -> None:
    fake.idle_first = True
    with provider.runtime("T4") as runtime:
        # The error is supplied only by the matching shell reply, following IOPub idle.
        with pytest.raises(RemoteError, match="fake error"):
            list(runtime.run("REPLY_ERROR", timeout=2))


def test_runtime_accepts_colab_device_and_lowercase(provider: colab.ColabProvider, fake: FakeColab) -> None:
    with provider.runtime(ColabDevice("l4")), provider.runtime("t4"):
        pass
    assert [r.body["runtimeSpec"]["accelerator"] for r in fake.requests if r.method == "POST"] == ["L4", "T4"]


def test_upload_creates_parent_dirs(provider: colab.ColabProvider, fake: FakeColab, tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"contents")
    with provider.runtime("T4") as runtime:
        runtime.upload(source, "/content/job/file")
        runtime.upload(source, "/content/job/second")

    puts = [(r.path, r.body["type"]) for r in fake.requests if r.method == "PUT"]
    assert puts[:3] == [
        ("/api/contents/content", "directory"),
        ("/api/contents/content/job", "directory"),
        ("/api/contents/content/job/file", "file"),
    ]
    assert puts[-1] == ("/api/contents/content/job/second", "file")


def test_close_is_idempotent_after_external_delete(provider: colab.ColabProvider, journal: Journal) -> None:
    runtime = provider.runtime("T4")
    provider.delete_runtime(runtime.name)
    runtime.close()
    runtime.close()
    assert journal.entries() == []


def test_close_deletes_runtime_when_socket_shutdown_raises(
    provider: colab.ColabProvider, fake: FakeColab, journal: Journal, monkeypatch: pytest.MonkeyPatch
) -> None:
    def shutdown() -> None:
        raise OSError("socket shutdown failed")

    runtime = provider.runtime("T4")
    monkeypatch.setattr(runtime, "_socket", SimpleNamespace(shutdown=shutdown))
    with pytest.raises(OSError, match="socket shutdown failed"):
        runtime.close()
    assert ("DELETE", f"/v1beta/{runtime.name}") in fake.calls
    assert journal.entries() == []
    runtime.close()
    assert fake.calls.count(("DELETE", f"/v1beta/{runtime.name}")) == 1


def test_connect_uses_api_override_and_authorized_session(
    fake: FakeColab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PHANTOMGPU_HOME", str(tmp_path))
    monkeypatch.setenv("PHANTOMGPU_API_BASE", fake.api_base)
    with requests.Session() as session:
        monkeypatch.setattr(phantomgpu, "authorized_session", lambda: session)
        assert phantomgpu.connect().accelerators() == ["T4", "L4", "A100", "G4"]
        monkeypatch.setenv("PHANTOMGPU_API_BASE", "http://unused.invalid")
        assert phantomgpu.connect(api_base=fake.api_base).accelerators() == ["T4", "L4", "A100", "G4"]
