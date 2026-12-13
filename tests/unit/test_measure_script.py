import importlib.util
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
import requests

from phantomgpu.core.errors import PhantomGPUError
from phantomgpu.journal import Journal
from phantomgpu.providers.colab import ColabProvider
from tests.fakes.colab import FakeColab

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "measure_self_stop.py"


class RecordingFake(FakeColab):
    """A FakeColab that remembers every instance and every proxy token it issues."""

    instances: list["RecordingFake"] = []

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.tokens: list[str] = []
        RecordingFake.instances.append(self)

    def issue_token(self, name: str) -> None:
        super().issue_token(name)
        self.tokens.append(self.runtimes[name]["connectionInfo"]["token"])


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("measure_self_stop", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dry_fakes(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[RecordingFake]:
    def never_live(*args: object, **kwargs: object) -> None:
        pytest.fail("a dry run must never connect to the real Colab API")

    RecordingFake.instances = []
    monkeypatch.setattr(script, "FakeColab", RecordingFake)
    monkeypatch.setattr(script, "connect", never_live)
    return RecordingFake.instances


@pytest.fixture
def fake() -> Iterator[RecordingFake]:
    server = RecordingFake()
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def provider(fake: RecordingFake) -> Iterator[ColabProvider]:
    with tempfile.TemporaryDirectory() as tmp, requests.Session() as session:
        yield ColabProvider(session, Journal(Path(tmp) / "runtimes.json"), api_base=fake.api_base)


def _deletes(fake: FakeColab) -> list[str]:
    return [path for method, path in fake.calls if method == "DELETE"]


def _assert_no_tokens(fakes: list[RecordingFake], output: str) -> None:
    tokens = [token for server in fakes for token in server.tokens]
    assert tokens
    assert not any(token in output for token in tokens)


def test_dry_run_self_stop_kill_records_disappearance_and_deletes(
    script: ModuleType, dry_fakes: list[RecordingFake], capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(["--dry-run"]) == 0
    output = capsys.readouterr()
    (server,) = dry_fakes
    assert "self-stop (kill)" in output.out
    assert "gone" in output.out
    assert server.contents["content/phantomgpu/watchdog.py"]["type"] == "file"
    assert "content/phantomgpu/heartbeat" in server.contents
    assert "execute_request" in server.kernel_messages
    assert _deletes(server) == ["/v1beta/runtimes/1"]
    assert server.runtimes == {}
    _assert_no_tokens(dry_fakes, output.out + output.err)


def test_dry_run_shutdown_mechanism(
    script: ModuleType, dry_fakes: list[RecordingFake], capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(["--dry-run", "--mechanism", "shutdown"]) == 0
    assert "self-stop (shutdown)" in capsys.readouterr().out
    assert _deletes(dry_fakes[0]) == ["/v1beta/runtimes/1"]


def test_watchdog_command_per_mechanism(script: ModuleType) -> None:
    kill = script.watchdog_code("kill")
    shutdown = script.watchdog_code("shutdown")
    for code in (kill, shutdown):
        compile(code, "<watchdog>", "exec")
        assert "'--stale', '60'" in code
        assert "/content/phantomgpu/heartbeat" in code
        assert "start_new_session=True" in code
    assert "--no-self-stop" not in kill and "shutdown -h now" not in kill
    assert "--no-self-stop" in shutdown
    assert "sudo -n shutdown -h now || kill -TERM 1" in shutdown


def test_dry_run_idle_only_runs_every_keepalive_variant(
    script: ModuleType, dry_fakes: list[RecordingFake], capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(["--dry-run", "--idle-only"]) == 0
    output = capsys.readouterr().out
    for variant in ("none", "getruntime", "websocket"):
        assert f"idle ({variant})" in output
    assert sorted(path for server in dry_fakes for path in _deletes(server)) == [
        "/v1beta/runtimes/1", "/v1beta/runtimes/2", "/v1beta/runtimes/3"
    ]
    assert all(server.runtimes == {} for server in dry_fakes)


@pytest.mark.parametrize("keepalive", ["none", "getruntime", "websocket"])
def test_dry_run_single_keepalive_variant(
    script: ModuleType, dry_fakes: list[RecordingFake], capsys: pytest.CaptureFixture[str], keepalive: str
) -> None:
    assert script.main(["--dry-run", "--idle-only", "--keepalive", keepalive]) == 0
    output = capsys.readouterr().out
    assert f"idle ({keepalive})" in output
    (server,) = dry_fakes
    gets = [path for method, path in server.calls if method == "GET" and path == "/v1beta/runtimes/1"]
    assert bool(gets) is (keepalive == "getruntime")
    assert ("execute_request" in server.kernel_messages) is False
    assert ("kernel_info_request" in server.kernel_messages) is (keepalive == "websocket")
    assert _deletes(server) == ["/v1beta/runtimes/1"]


def test_dry_run_token_refresh_keeps_socket_past_expiry(
    script: ModuleType, dry_fakes: list[RecordingFake], capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(["--dry-run", "--token-refresh"]) == 0
    output = capsys.readouterr()
    (server,) = dry_fakes
    assert "socket survived the token refresh" in output.out
    assert server.kernel_messages.count("execute_request") >= 3
    assert server.websocket_sessions and len(set(server.websocket_sessions)) == 1
    assert _deletes(server) == ["/v1beta/runtimes/1"]
    _assert_no_tokens(dry_fakes, output.out + output.err)


def test_token_refresh_records_reconnect_after_drop(
    script: ModuleType, fake: RecordingFake, provider: ColabProvider, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.token_lifetime = 1.5
    timing = script.Timing(
        poll_interval=0.05, token_refresh_cap=5, execute_interval=0.2, refresh_before=1.0, cleanup_margin=0.5,
        kernel_timeout=5,
    )
    timer = threading.Timer(1.0, setattr, (fake, "drop_websocket", True))
    timer.start()
    try:
        assert script.measure(script.parse_args(["--token-refresh"]), provider, timing) == 0
    finally:
        timer.cancel()
    output = capsys.readouterr().out
    assert "reconnect ok" in output
    assert "needed a reconnect" in output
    assert _deletes(fake) == ["/v1beta/runtimes/1"]


def test_window_end_without_disappearance_still_deletes(
    script: ModuleType, fake: RecordingFake, provider: ColabProvider, capsys: pytest.CaptureFixture[str]
) -> None:
    timing = script.Timing(poll_interval=0.05, idle_cap=1.0, cleanup_margin=0.2, kernel_timeout=5)

    assert script.measure(script.parse_args(["--idle-only", "--keepalive", "none"]), provider, timing) == 0
    assert "still listed" in capsys.readouterr().out
    assert _deletes(fake) == ["/v1beta/runtimes/1"]
    assert fake.runtimes == {}


def test_hard_cap_interrupts_a_blocked_call_and_deletes(
    script: ModuleType, fake: RecordingFake, provider: ColabProvider,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    timing = script.Timing(poll_interval=0.05, idle_cap=1.0, cleanup_margin=0.2, kernel_timeout=5)
    monkeypatch.setattr(script, "sleep", lambda seconds: time.sleep(30))
    started = time.monotonic()

    assert script.measure(script.parse_args(["--idle-only", "--keepalive", "none"]), provider, timing) == 0
    assert time.monotonic() - started < 5
    assert "hard cap" in capsys.readouterr().out
    assert _deletes(fake) == ["/v1beta/runtimes/1"]
    assert fake.runtimes == {}


def test_failure_mid_measurement_deletes_runtime(
    script: ModuleType, fake: RecordingFake, provider: ColabProvider,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    def broken_probe(runtime: object) -> str:
        raise PhantomGPUError("probe exploded")

    monkeypatch.setattr(script, "_jupyter_status", broken_probe)
    assert script.measure(script.parse_args([]), provider, script.DRY_RUN) == 1
    assert "failed: probe exploded" in capsys.readouterr().out
    assert _deletes(fake) == ["/v1beta/runtimes/1"]
    assert fake.runtimes == {}


def test_interrupt_mid_measurement_deletes_runtime(
    script: ModuleType, fake: RecordingFake, provider: ColabProvider,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    def interrupt(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(script, "_start_watchdog", interrupt)
    assert script.measure(script.parse_args([]), provider, script.DRY_RUN) == 130
    assert "interrupted" in capsys.readouterr().out
    assert _deletes(fake) == ["/v1beta/runtimes/1"]
    assert fake.runtimes == {}


@pytest.mark.parametrize(
    "argv",
    [
        ["--keepalive", "none"],
        ["--token-refresh", "--keepalive", "websocket"],
        ["--idle-only", "--mechanism", "shutdown"],
        ["--idle-only", "--token-refresh"],
    ],
)
def test_rejects_options_from_other_modes(script: ModuleType, argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        script.parse_args(argv)
    assert exit_info.value.code == 2


def test_live_caps_match_the_plan(script: ModuleType) -> None:
    assert script.LIVE.self_stop_cap == 50 * 60
    assert script.LIVE.self_stop_window == 45 * 60
    assert script.LIVE.idle_cap == 45 * 60
    assert script.LIVE.token_refresh_cap == 70 * 60
    assert script.LIVE.poll_interval == 60
    assert script.LIVE.execute_interval == 5 * 60
    assert script.WATCHDOG_STALE_S == 60
