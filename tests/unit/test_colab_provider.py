import os
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
import requests

import phantomgpu
from phantomgpu import ColabDevice, ExecutionEvent, ExecutionTimeout, GPUUnavailable, RemoteError
from phantomgpu.journal import Journal
from phantomgpu.providers import colab
from tests.fakes.colab import FakeColab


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


def test_expired_proxy_token_is_refreshed(provider: colab.ColabProvider, fake: FakeColab) -> None:
    fake.token_lifetime = 2
    with provider.runtime("T4") as runtime:
        time.sleep(3)
        assert list(runtime.run("ok", timeout=2)) == [ExecutionEvent("stdout", {"text": "ran:ok"})]
        assert ("GET", f"/v1beta/{runtime.name}") in fake.calls


@pytest.mark.parametrize("on_websocket", [False, True])
def test_runtime_auth_rejection_refreshes_once(
    provider: colab.ColabProvider, fake: FakeColab, on_websocket: bool
) -> None:
    with provider.runtime("T4") as runtime:
        if on_websocket:
            fake.reject_websocket_once = True
        else:
            fake.reject_rest_once = True
        assert list(runtime.run("ok", timeout=2)) == [ExecutionEvent("stdout", {"text": "ran:ok"})]
        assert fake.calls.count(("GET", f"/v1beta/{runtime.name}")) == 1


def test_websocket_without_origin_and_with_client_agent(provider: colab.ColabProvider, fake: FakeColab) -> None:
    with provider.runtime("T4") as runtime:
        assert ("POST", "/api/kernels") not in fake.calls
        assert list(runtime.run("ok", timeout=2)) == [ExecutionEvent("stdout", {"text": "ran:ok"})]
    assert fake.websocket_headers == [("phantomgpu", False)]
    assert fake.kernel_messages == ["kernel_info_request", "execute_request"]


def test_reconnect_once_on_dropped_socket(provider: colab.ColabProvider, fake: FakeColab) -> None:
    fake.drop_websocket = True
    with provider.runtime("T4") as runtime:
        events = list(runtime.run("print('hello')", timeout=2))
        assert fake.calls.count(("GET", f"/v1beta/{runtime.name}")) == 1
    assert events == [ExecutionEvent("stdout", {"text": "hello\n"})]
    first_session, second_session = fake.websocket_sessions
    assert UUID(first_session) == UUID(second_session)
    assert fake.kernel_messages.count("execute_request") == 1


def test_upload_download_roundtrip_bytes_exact(provider: colab.ColabProvider, tmp_path: Path) -> None:
    source, destination = tmp_path / "source", tmp_path / "destination"
    data = os.urandom(1_000_000)
    source.write_bytes(data)

    with provider.runtime("T4") as runtime:
        runtime.upload(source, "/data #?.bin")
        runtime.download("/data #?.bin", destination)

    assert destination.read_bytes() == data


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
