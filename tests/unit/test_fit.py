import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest

import phantomgpu.fit as fit_module
from phantomgpu.fit import fit

STANDARD_CONFIG = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 32768,
}
MODEL_ID = "test/model"


def install_fake_hub(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    files: dict[str, int],
    blobs: dict[str, dict],
    *,
    expected_token: str | None = None,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    if expected_token is not None:
        monkeypatch.setenv("HF_TOKEN", expected_token)

    class FakeApi:
        def __init__(self, *, token: str | None) -> None:
            assert token == expected_token

        def model_info(self, model_id: str, *, files_metadata: bool) -> SimpleNamespace:
            assert model_id == MODEL_ID
            assert files_metadata
            siblings = [SimpleNamespace(rfilename=name, size=size) for name, size in files.items()]
            return SimpleNamespace(siblings=siblings)

    def download(model_id: str, filename: str, *, token: str | None) -> str:
        assert model_id == MODEL_ID
        assert token == expected_token
        path = tmp_path / filename
        path.write_text(json.dumps(blobs[filename]), encoding="utf-8")
        return str(path)

    monkeypatch.setattr(fit_module, "HfApi", FakeApi)
    monkeypatch.setattr(fit_module, "hf_hub_download", download)


def test_fit_sums_only_unique_indexed_shards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    files = {
        "model-00001-of-00002.safetensors": 3_000_000_000,
        "model-00002-of-00002.safetensors": 1_000_000_000,
        "consolidated.safetensors": 4_000_000_000,
        "model.safetensors.index.json": 100,
    }
    blobs = {
        "model.safetensors.index.json": {
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
                "c": "model-00001-of-00002.safetensors",
            },
        },
        "config.json": STANDARD_CONFIG,
    }
    install_fake_hub(monkeypatch, tmp_path, files, blobs, expected_token="fake-hf-token")
    assert fit(MODEL_ID, 16.0).weights_gb == pytest.approx(4.0)


@pytest.mark.parametrize("safetensors_size, expected_gb", [(2_000_000_000, 2.0), (0, 5.0)])
def test_fit_prefers_root_safetensors_then_root_bin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, safetensors_size: int, expected_gb: float
) -> None:
    files = {
        "model.safetensors": safetensors_size,
        "pytorch_model.bin": 5_000_000_000,
        "onnx/model.safetensors": 9_000_000_000,
        "onnx/pytorch_model.bin": 7_000_000_000,
    }
    install_fake_hub(monkeypatch, tmp_path, files, {"config.json": STANDARD_CONFIG})
    assert fit(MODEL_ID, 16.0).weights_gb == pytest.approx(expected_gb)


def test_fit_standard_kv_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    files = {"model.safetensors": 1_000_000_000}
    install_fake_hub(monkeypatch, tmp_path, files, {"config.json": STANDARD_CONFIG})
    result = fit(MODEL_ID, 16.0)
    assert result.kv_bytes_per_token == 256
    assert result.max_model_len == 32768
    with pytest.raises(FrozenInstanceError):
        result.max_model_len = 2048


def test_fit_mla_kv_cache_and_context_cap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    files = {"model.safetensors": 1_000_000_000}
    mla_config = {
        "num_hidden_layers": 2,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "max_position_embeddings": 10000,
    }
    install_fake_hub(monkeypatch, tmp_path, files, {"config.json": {"text_config": mla_config}})
    result = fit(MODEL_ID, 16.0)
    assert result.kv_bytes_per_token == 2304
    assert result.max_model_len == 8192


@pytest.mark.parametrize(
    "options, expected_len",
    [({}, 8192), ({"gpu_util": 1.0}, 16384), ({"overhead_gb": 7.0}, 4096), ({"overhead_gb": 9.0}, 2048)],
)
def test_fit_selects_context_by_gpu_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, options: dict[str, float], expected_len: int
) -> None:
    files = {"model.safetensors": 4_000_000_000}
    config = {"num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32}
    install_fake_hub(monkeypatch, tmp_path, files, {"config.json": config})
    assert fit(MODEL_ID, 16.0, **options).max_model_len == expected_len


def test_fit_returns_no_context_when_weights_exceed_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    files = {"model.safetensors": 40_000_000_000}
    install_fake_hub(monkeypatch, tmp_path, files, {"config.json": STANDARD_CONFIG})
    assert fit(MODEL_ID, 16.0).max_model_len is None
