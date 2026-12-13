"""Opt-in tests against the real Colab API. They spend compute units.

Run with ``PHANTOMGPU_LIVE=1 pytest tests/live -v`` after ``phantomgpu login``.
Every test deletes what it creates, also on failure, and checks that nothing it created is left.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

import phantomgpu
from phantomgpu.cli import main
from phantomgpu.providers.colab import ColabProvider

pytestmark = pytest.mark.skipif(
    os.environ.get("PHANTOMGPU_LIVE") != "1", reason="live Colab test; set PHANTOMGPU_LIVE=1 to run"
)

NVIDIA_SMI = (
    "import subprocess\n"
    "print(subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True).stdout)\n"
)
TRAIN_SCRIPT = (
    "import subprocess\n"
    "from pathlib import Path\n"
    "gpu = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, check=True).stdout\n"
    "Path('out').mkdir(exist_ok=True)\n"
    "Path('out/result.txt').write_text(f'gpu={gpu.strip()}\\n')\n"
)


@pytest.fixture
def provider() -> Iterator[ColabProvider]:
    """Yield a live provider and delete any runtime that appeared while the test ran."""
    client = phantomgpu.connect()
    before = set(client.list_runtimes())
    try:
        yield client
    finally:
        leaked = set(client.list_runtimes()) - before
        for name in leaked:
            client.delete_runtime(name)
        assert not leaked, f"runtimes left behind and now deleted: {sorted(leaked)}"
        assert not set(client.list_runtimes()) - before


def test_live_t4_roundtrip(provider: ColabProvider, tmp_path: Path) -> None:
    name = None
    try:
        with provider.runtime("T4") as runtime:
            name = runtime.name
            events = list(runtime.run(NVIDIA_SMI, timeout=300))
            output = "".join(event.content["text"] for event in events if event.kind == "stdout")
            assert "T4" in output

            payload = os.urandom(256 * 1024)
            local = tmp_path / "payload.bin"
            local.write_bytes(payload)
            runtime.upload(local, "/content/phantomgpu-live/payload.bin")
            back = tmp_path / "back.bin"
            runtime.download("/content/phantomgpu-live/payload.bin", back)
            assert back.read_bytes() == payload
    finally:
        if name is not None:
            provider.delete_runtime(name)  # Idempotent: a runtime that is already gone counts as deleted.
    assert name not in provider.list_runtimes()


def test_live_cli_run(
    provider: ColabProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "train.py").write_text(TRAIN_SCRIPT)
    monkeypatch.chdir(tmp_path)

    code = main([
        "run", "--gpu", "t4", "--dir", str(project), "--no-requirements", "--max-hours", "0.5",
        "--fetch", "out/result.txt", "train.py",
    ])

    assert code == 0, capsys.readouterr().err
    assert "T4" in (tmp_path / "phantomgpu-out" / "out" / "result.txt").read_text()
