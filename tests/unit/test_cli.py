import json
import os
import signal
import subprocess
import sys
import time
import webbrowser
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
import requests
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

import phantomgpu
from phantomgpu import auth, jobs
from phantomgpu.cli import main
from phantomgpu.journal import Journal, JournalEntry
from tests.fakes.colab import ACTIVE_RUNTIME_ERROR, FakeColab


@pytest.fixture(autouse=True)
def phantomgpu_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "config"
    home.mkdir()
    monkeypatch.setenv("PHANTOMGPU_HOME", str(home))
    monkeypatch.delenv("PHANTOMGPU_CLIENT_SECRET", raising=False)
    return home


@pytest.fixture
def token(phantomgpu_home: Path) -> None:
    (phantomgpu_home / "token.json").write_text(
        json.dumps({
            "token": "test-access-token",
            "refresh_token": "test-refresh-token",
            "client_id": "test-client-id",
            "client_secret": "test-client-secret",
            "expiry": "2099-01-01T00:00:00Z",
        })
    )


@pytest.fixture
def fake(token: None, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeColab]:
    server = FakeColab()
    server.start()
    monkeypatch.setenv("PHANTOMGPU_API_BASE", server.api_base)
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def project(fake: FakeColab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake.exec_real = True
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        jobs, "run_job", partial(jobs.run_job, remote_root=str(tmp_path / "remote"), self_stop=False)
    )
    return root


@pytest.fixture
def dead_pid() -> int:
    with subprocess.Popen([sys.executable, "-c", "pass"]) as process:
        process.wait()
        return process.pid


@pytest.fixture
def client_secret(tmp_path: Path) -> Path:
    source = tmp_path / "client_secret_test.json"
    source.write_text(json.dumps({"installed": {
        "client_id": "test-client-id",
        "client_secret": "test-client-secret",
        "auth_uri": "https://example.invalid/authorize",
        "token_uri": "https://example.invalid/token",
        "redirect_uris": ["http://localhost"],
    }}))
    return source


def _seed(fake: FakeColab, name: str, pid: int, *, mode: str = "attached", operation: str | None = None) -> None:
    fake.runtimes[name] = {"name": name}
    if operation is not None:
        fake.operations[operation] = name
    Journal().add(JournalEntry(name, "T4", time.time(), pid, None if operation else name, operation, mode))


def test_gpus_lists_eligible(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["gpus"]) == 0
    assert capsys.readouterr().out.split() == ["T4", "L4", "A100", "G4"]
    assert fake.calls[0] == ("GET", "/v1beta/runtimes")


def test_not_logged_in_exit_3(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["gpus"]) == 3
    assert "run: phantomgpu login" in capsys.readouterr().err


def test_run_gpu_unavailable_exit_4(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--gpu", "H100", "train.py"]) == 4
    error = capsys.readouterr().err
    assert "H100" in error and "T4, L4, A100, G4" in error
    assert ("POST", "/v1beta/runtimes") not in fake.calls
    assert Journal().entries() == []


def test_run_with_active_runtime_exit_4(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    fake.operation_error = ACTIVE_RUNTIME_ERROR

    assert main(["run", "--gpu", "T4", "train.py"]) == 4
    assert "See `phantomgpu ps`; stop it with `phantomgpu rm NAME`." in capsys.readouterr().err
    assert Journal().entries() == []


def test_run_passes_through_job_exit_code_and_cleans_up(
    fake: FakeColab, project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / "train.py").write_text("import sys\nprint('out')\nprint('err', file=sys.stderr)\nsys.exit(7)\n")

    assert main(["run", "--gpu", "t4", "--shape", "SHAPE_HIGHMEM", "train.py"]) == 7
    output = capsys.readouterr()
    assert output.out == "out\n"
    assert output.err == "err\n"
    create = next(
        request for request in fake.requests if request.method == "POST" and request.path == "/v1beta/runtimes"
    )
    assert create.body["runtimeSpec"] == {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}
    assert ("DELETE", "/v1beta/runtimes/1") in fake.calls
    assert Journal().entries() == []


def test_ps_marks_orphans_and_rm_orphans_deletes(
    fake: FakeColab, dead_pid: int, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(fake, "runtimes/abandoned", dead_pid)
    _seed(fake, "runtimes/active", os.getpid())
    fake.runtimes["runtimes/external"] = {"name": "runtimes/external"}
    Journal().add(JournalEntry("stale", "T4", time.time(), dead_pid, "runtimes/gone"))

    assert main(["ps"]) == 0
    output = capsys.readouterr().out
    assert "runtimes/abandoned\tORPHAN" in output
    assert f"runtimes/active\towned (pid {os.getpid()}, alive)" in output
    assert "runtimes/external\tnot phantomgpu" in output
    assert {entry.name for entry in Journal().entries()} == {"runtimes/active"}

    _seed(fake, "runtimes/on-demand", dead_pid)
    assert main(["rm", "--orphans"]) == 0
    assert ("DELETE", "/v1beta/runtimes/on-demand") in fake.calls
    assert set(fake.runtimes) == {"runtimes/active", "runtimes/external"}


def test_orphans_auto_deleted_on_start(
    fake: FakeColab, dead_pid: int, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(fake, "runtimes/abandoned", dead_pid)
    _seed(fake, "runtimes/detached", dead_pid, mode="detached")

    assert main(["gpus"]) == 0
    assert "deleted orphaned runtime runtimes/abandoned (was burning compute units)" in capsys.readouterr().out
    assert ("DELETE", "/v1beta/runtimes/abandoned") in fake.calls
    assert set(fake.runtimes) == {"runtimes/detached"}
    assert [entry.name for entry in Journal().entries()] == ["runtimes/detached"]


def test_cli_start_keeps_concurrent_run_missing_from_runtime_list(fake: FakeColab) -> None:
    entry = JournalEntry("creating", "T4", time.time(), os.getpid(), name="runtimes/creating")
    Journal().add(entry)

    result = subprocess.run(
        [sys.executable, "-m", "phantomgpu.cli", "gpus"], capture_output=True, text=True, timeout=10, check=True,
    )

    assert result.stdout.split() == ["T4", "L4", "A100", "G4"]
    assert Journal().entries() == [entry]


def test_orphan_cleanup_keeps_live_entry_written_during_delete(
    fake: FakeColab, dead_pid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "runtimes/abandoned"
    _seed(fake, name, dead_pid)
    live = JournalEntry("concurrent", "T4", time.time(), os.getpid(), name=name)

    def record_live_entry(response: requests.Response, **kwargs: object) -> None:
        if response.request.method == "DELETE":
            Journal().add(live)

    with auth.authorized_session() as session:
        session.hooks["response"].append(record_live_entry)
        monkeypatch.setattr(phantomgpu, "authorized_session", lambda: session)
        assert main(["gpus"]) == 0

    assert Journal().entries() == [live]


def test_interrupted_create_resolves_only_when_operation_is_known(
    fake: FakeColab, dead_pid: int, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(fake, "runtimes/interrupted", dead_pid, operation="operations/1")
    Journal().add(JournalEntry("unknown", "T4", time.time(), dead_pid))
    fake.runtimes["runtimes/external"] = {"name": "runtimes/external"}

    assert main(["rm", "--orphans"]) == 0
    assert ("GET", "/v1/operations/1") in fake.calls
    assert ("DELETE", "/v1beta/runtimes/interrupted") in fake.calls
    assert set(fake.runtimes) == {"runtimes/external"}
    assert [entry.request_id for entry in Journal().entries()] == ["unknown"]
    assert "warning: an interrupted create may have left a runtime; check phantomgpu ps" in capsys.readouterr().err


def test_rm_prompts_only_for_unowned_runtime(
    fake: FakeColab, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(fake, "runtimes/owned", os.getpid())
    fake.runtimes["runtimes/external"] = {"name": "runtimes/external"}
    answers = iter(("n", "yes"))

    def confirm(prompt: str) -> str:
        assert "runtimes/external" in prompt
        return next(answers)

    monkeypatch.setattr("builtins.input", confirm)
    assert main(["rm", "runtimes/owned"]) == 0
    assert main(["rm", "runtimes/external"]) == 0
    assert set(fake.runtimes) == {"runtimes/external"}
    assert main(["rm", "runtimes/external"]) == 0
    assert fake.runtimes == {}
    assert Journal().entries() == []


def test_setup_with_client_secret_skips_console(
    client_secret: Path, phantomgpu_home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected(*args: object) -> None:
        pytest.fail("Explicit client-secret setup must skip the console wizard")

    monkeypatch.setattr(webbrowser, "open", unexpected)
    monkeypatch.setattr("builtins.input", unexpected)

    assert main(["setup", "--client-secret", str(client_secret)]) == 0
    installed = phantomgpu_home / "client_secret.json"
    assert installed.read_bytes() == client_secret.read_bytes()
    assert "test-client-secret" not in capsys.readouterr().out


def test_setup_wizard_installs_newest_download(
    client_secret: Path, phantomgpu_home: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    old = downloads / "client_secret_old.json"
    old.touch()
    os.utime(old, (1, 1))
    contents = client_secret.read_bytes()
    client_secret.rename(downloads / client_secret.name)
    opened: list[str] = []

    paused: list[str] = []

    def wait_for_enter(prompt: str) -> str:
        instruction, url = auth.SETUP_STEPS[len(paused)]
        paused.append(url)
        assert opened[-1] == url
        assert instruction in capsys.readouterr().out
        return ""

    monkeypatch.setattr(webbrowser, "open", opened.append)
    monkeypatch.setattr("builtins.input", wait_for_enter)

    assert main(["setup"]) == 0
    assert opened == paused == [url for _, url in auth.SETUP_STEPS]
    assert (phantomgpu_home / "client_secret.json").read_bytes() == contents


def test_login_passes_client_secret(
    client_secret: Path, phantomgpu_home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def authorize(self: InstalledAppFlow, *, port: int, open_browser: bool) -> Credentials:
        return Credentials(token="test-access-token")

    monkeypatch.setattr(InstalledAppFlow, "run_local_server", authorize)
    assert main(["login", "--client-secret", str(client_secret)]) == 0
    assert (phantomgpu_home / "client_secret.json").read_bytes() == client_secret.read_bytes()
    assert (phantomgpu_home / "token.json").is_file()
    assert "test-access-token" not in capsys.readouterr().out


def test_run_module_flag(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    package = project / "src"
    package.mkdir()
    (package / "app.py").write_text(
        "import sys\nassert __package__ == 'src'\nassert sys.argv[1:] == ['--epochs', '1']\nprint('module ran')\n"
    )

    assert main(["run", "--gpu", "t4", "-m", "src.app", "--", "--epochs", "1"]) == 0
    assert capsys.readouterr().out == "module ran\n"


def test_run_args_after_double_dash_reach_script(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (project / "train.py").write_text(
        "import sys\nassert sys.argv[1:] == ['--epochs', '3', '--gpu', 'x', '--', 'two words']\nprint('script ran')\n"
    )

    assert main(["run", "--gpu", "t4", "train.py", "--", "--epochs", "3", "--gpu", "x", "--", "two words"]) == 0
    assert capsys.readouterr().out == "script ran\n"


@pytest.mark.parametrize("after_entry", [["--no-requirements"], ["arg"], ["--gpu", "L4"]])
def test_run_rejects_arguments_after_entry_without_separator(after_entry: list[str]) -> None:
    assert main(["run", "--gpu", "T4", "train.py", *after_entry]) == 2


@pytest.mark.parametrize("no_requirements", [False, True])
def test_run_detects_default_requirements_and_allows_opt_out(
    project: Path, monkeypatch: pytest.MonkeyPatch, no_requirements: bool
) -> None:
    monkeypatch.setenv("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    (project / "requirements.txt").write_text("--no-index\n")
    (project / "train.py").write_text(
        "from pathlib import Path\n"
        f"assert Path('../requirements.txt').is_file() is {not no_requirements!r}\n"
    )
    options = ["--no-requirements"] if no_requirements else []

    assert main(["run", "--gpu", "t4", *options, "train.py"]) == 0


def test_sigterm_during_create_runs_cleanup(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    def original_handler(signum: int, frame: object) -> None:
        pytest.fail("main did not intercept SIGTERM")

    def interrupt(response: requests.Response, **kwargs: object) -> None:
        if response.request.method == "POST" and response.url.partition("?")[0].endswith("/v1beta/runtimes"):
            signal.raise_signal(signal.SIGTERM)

    with auth.authorized_session() as session:
        session.hooks["response"].append(interrupt)
        monkeypatch.setattr(phantomgpu, "authorized_session", lambda: session)
        previous = signal.signal(signal.SIGTERM, original_handler)
        try:
            assert main(["run", "--gpu", "T4", "train.py"]) == 130
            assert signal.getsignal(signal.SIGTERM) is original_handler
        finally:
            signal.signal(signal.SIGTERM, previous)
    assert ("DELETE", "/v1beta/runtimes/1") in fake.calls
    assert Journal().entries() == []
