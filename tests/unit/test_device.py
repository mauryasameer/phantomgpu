import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

import phantomgpu


@pytest.mark.parametrize("spec", ["colab:t4", "CoLaB:T4"])
def test_colab_spec_case_insensitive(spec: str) -> None:
    assert phantomgpu.resolve_device(spec) == phantomgpu.ColabDevice("T4")


@pytest.mark.parametrize("spec", ["cpu", "cuda", "mps"])
def test_explicit_local_device_passes_through(spec: str) -> None:
    assert phantomgpu.resolve_device(spec) == spec


def test_auto_without_torch_is_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    assert phantomgpu.resolve_device() == "cpu"


@pytest.mark.parametrize(
    ("cuda_available", "mps_available", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_prefers_cuda_then_mps(
    monkeypatch: pytest.MonkeyPatch, cuda_available: bool, mps_available: bool, expected: str
) -> None:
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: cuda_available)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps_available))
    monkeypatch.setitem(sys.modules, "torch", torch)

    assert phantomgpu.resolve_device("auto") == expected


@pytest.mark.parametrize("spec", ["gpu", "colab", "colab:"])
def test_invalid_spec_message(spec: str) -> None:
    with pytest.raises(ValueError) as error:
        phantomgpu.resolve_device(spec)

    assert str(error.value) == "device must be auto, cpu, cuda, mps or colab:<gpu>"


def test_import_does_not_import_torch() -> None:
    result = subprocess.run(
        [sys.executable, "-c", "import sys; import phantomgpu.device; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
