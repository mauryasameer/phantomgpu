import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterator
from importlib import resources
from pathlib import Path

import pytest
import requests

from phantomgpu import PhantomGPUError, jobs
from phantomgpu.core.interfaces import ExecutionEvent, Runtime
from phantomgpu.journal import Journal
from phantomgpu.providers.colab import ColabProvider
from tests.fakes.colab import FakeColab


@pytest.fixture
def runtime(tmp_path: Path) -> Iterator[Runtime]:
    fake = FakeColab(exec_real=True)
    fake.start()
    try:
        with requests.Session() as session:
            provider = ColabProvider(session, Journal(tmp_path / "runtimes.json"), api_base=fake.api_base)
            with provider.runtime("T4") as rt:
                yield rt
    finally:
        fake.stop()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "project"
    root.mkdir()
    return root


def _run_job(
    runtime: Runtime,
    root: Path,
    entry: str = "train.py",
    *,
    args: list[str] | None = None,
    module: bool = False,
    requirements: Path | None = None,
    fetch: list[str] | None = None,
    max_hours: float = jobs.DEFAULT_MAX_HOURS,
    on_event: Callable[[ExecutionEvent], None] = lambda event: None,
) -> int:
    return jobs.run_job(
        runtime,
        root,
        entry,
        args or [],
        module=module,
        requirements=requirements,
        fetch=fetch or [],
        excludes=[],
        max_hours=max_hours,
        on_event=on_event,
        remote_root=str(root.parent / "remote"),
        self_stop=False,
    )


def test_pack_excludes_secrets_and_vcs(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        ".env", ".env.local", "token.json", "client_secret_x.json", ".git/config", ".venv/bin/python",
        "src/cert.pem", "src/private.key", "src/.env", "src/train.py",
    ):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (project / "env-link").symlink_to(project / ".env")
    monkeypatch.setattr(tempfile, "tempdir", str(project.parent))

    with tarfile.open(jobs.pack_project(project), "r:gz") as archive:
        assert archive.getnames() == ["src/train.py"]


def test_pack_extra_excludes(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (project / "cache").mkdir()
    (project / "cache" / "data").touch()
    (project / "src").mkdir()
    for name in ("train.py", "scratch.log", "src/draft.py", "src/__init__.py"):
        (project / name).touch()
    monkeypatch.setattr(tempfile, "tempdir", str(project.parent))

    with tarfile.open(jobs.pack_project(project, excludes=iter(("cache", "*.log", "src/draft.py"))), "r:gz") as archive:
        assert sorted(archive.getnames()) == ["src/__init__.py", "train.py"]


def test_run_job_returns_exit_code_and_streams_output(runtime: Runtime, project: Path) -> None:
    (project / "train.py").write_text(
        "import sys\n"
        "import time\n"
        "from pathlib import Path\n"
        "print('hello')\n"
        "for _ in range(200):\n"
        "    if Path('ready').exists():\n"
        "        break\n"
        "    time.sleep(0.02)\n"
        "else:\n"
        "    sys.exit(1)\n"
        "print('stderr text', file=sys.stderr)\n"
        "sys.stdout.write('no trailing newline')\n"
        "sys.exit(3)\n"
    )
    events: list[ExecutionEvent] = []

    def on_event(event: ExecutionEvent) -> None:
        events.append(event)
        if event.kind == "stdout" and "hello" in event.content["text"]:
            (project.parent / "remote" / "job" / "ready").touch()

    assert _run_job(runtime, project, on_event=on_event) == 3
    stdout = "".join(event.content["text"] for event in events if event.kind == "stdout")
    assert stdout == "hello\nno trailing newline"
    assert any(event.kind == "stderr" and "stderr text" in event.content["text"] for event in events)
    assert all(jobs.EXIT_MARKER not in event.content.get("text", "") for event in events)


def test_fetch_downloads_outputs(runtime: Runtime, project: Path) -> None:
    (project / "train.py").write_text(
        "from pathlib import Path\n"
        "Path('metrics.json').write_text('{}')\n"
        "Path('output/checkpoints').mkdir(parents=True)\n"
        "Path('output/checkpoints/weights').write_bytes(b'model')\n"
        "raise SystemExit(3)\n"
    )

    assert _run_job(runtime, project, fetch=["metrics.json", "output/checkpoints"]) == 3
    out = project.parent / "phantomgpu-out"
    assert (out / "metrics.json").read_text() == "{}"
    assert (out / "output/checkpoints/weights").read_bytes() == b"model"


def test_run_job_module_entry_with_package_imports(
    runtime: Runtime, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(project.parent / "extra"))
    package = project / "src"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "util.py").write_text("MESSAGE = 'hello from package'\n")
    (package / "app.py").write_text(
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n"
        "from src import util\n"
        "job, extra = os.environ['PYTHONPATH'].split(os.pathsep)\n"
        "assert Path(job).resolve() == Path.cwd() == Path(__file__).resolve().parents[1]\n"
        "assert Path(extra).resolve() == Path.cwd().parents[1] / 'extra'\n"
        "assert sys.argv[1:] == ['--epochs', '1', 'argument with spaces and quotes \\\"']\n"
        "print(util.MESSAGE)\n"
    )
    events: list[ExecutionEvent] = []

    assert _run_job(
        runtime, project, "src.app", module=True, args=["--epochs", "1", 'argument with spaces and quotes "'],
        on_event=events.append,
    ) == 0
    assert ExecutionEvent("stdout", {"text": "hello from package\n"}) in events


def test_heartbeat_updates_while_kernel_is_busy(
    runtime: Runtime, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs, "HEARTBEAT_INTERVAL_S", 0.01)
    (project / "train.py").write_text(
        "import time\n"
        "from pathlib import Path\n"
        "heartbeat = Path('../heartbeat')\n"
        "original = heartbeat.stat().st_mtime_ns\n"
        "for _ in range(200):\n"
        "    if heartbeat.stat().st_mtime_ns != original:\n"
        "        break\n"
        "    time.sleep(0.02)\n"
        "else:\n"
        "    raise SystemExit(1)\n"
    )

    assert _run_job(runtime, project) == 0


def _check_watchdog_kills(tmp_path: Path, *, stale: str, max_hours: str) -> str:
    heartbeat = tmp_path / "heartbeat"
    heartbeat.touch()
    pidfile = tmp_path / "job.pid"
    watchdog = resources.files("phantomgpu.remote").joinpath("watchdog.py")
    with resources.as_file(watchdog) as script, subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    ) as job:
        try:
            pidfile.write_text(str(job.pid))
            subprocess.run(
                [sys.executable, str(script), "--heartbeat", str(heartbeat), "--stale", stale,
                 "--max-hours", max_hours, "--pidfile", str(pidfile), "--no-self-stop"],
                check=True,
                timeout=5,
            )
            assert job.wait(timeout=1) < 0
        finally:
            if job.poll() is None:
                job.kill()
    return (tmp_path / "watchdog.log").read_text()


def test_watchdog_kills_on_stale_heartbeat(tmp_path: Path) -> None:
    assert "heartbeat" in _check_watchdog_kills(tmp_path, stale="1", max_hours="1")


def test_watchdog_enforces_max_hours(tmp_path: Path) -> None:
    assert "max-hours" in _check_watchdog_kills(tmp_path, stale="60", max_hours="0.0005")


def test_requirements_outside_dir_uploaded(
    runtime: Runtime, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    requirements = project.parent / "deps.txt"
    requirements.write_text("--no-index\n")
    (project / "train.py").write_text(
        "from pathlib import Path\nassert Path('../requirements.txt').read_text() == '--no-index\\n'\n"
    )

    assert _run_job(runtime, project, requirements=requirements) == 0


def test_max_hours_expiring_before_install_prevents_job_start(
    runtime: Runtime, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    requirements = project.parent / "deps.txt"
    requirements.write_text("--no-index\n")
    (project / "train.py").write_text("from pathlib import Path\nPath('started').touch()\n")
    remote = project.parent / "remote"
    upload = runtime.upload

    def wait_until_expired(local: str | Path, remote_path: str) -> None:
        if Path(local) == requirements:
            log = remote / "watchdog.log"
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if log.exists() and "max-hours limit reached" in log.read_text():
                    break
                time.sleep(0.02)
            else:
                pytest.fail("watchdog did not reach the time limit")
        upload(local, remote_path)

    monkeypatch.setattr(runtime, "upload", wait_until_expired)

    with pytest.raises(PhantomGPUError, match="Requirements installation exited with code -9"):
        _run_job(runtime, project, requirements=requirements, max_hours=0.00005)
    assert not (remote / "job" / "started").exists()


def test_watchdog_ships_as_package_data() -> None:
    assert resources.files("phantomgpu.remote").joinpath("watchdog.py").is_file()
