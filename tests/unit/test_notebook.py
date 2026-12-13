import ast
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "colab_serve_hf.ipynb"


@pytest.fixture(scope="module")
def code_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text())
    assert nb["nbformat"] == 4
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def python_only(src: str) -> str:
    return "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("!"))


def test_every_code_cell_compiles(code_cells: list[str]) -> None:
    for src in code_cells:
        ast.parse(python_only(src))


def test_colab_form_line_is_intact(code_cells: list[str]) -> None:
    picker = code_cells[0]
    assert picker.startswith("# @title Pick a model")
    form = [line for line in picker.splitlines() if line.startswith("MODEL_ID = ")]
    assert len(form) == 1 and "# @param [" in form[0] and "{allow-input: true}" in form[0]


def tunnel_pattern(code_cells: list[str]) -> str:
    cell = next(src for src in code_cells if "trycloudflare" in src)
    return re.search(r're\.search\(r"([^"]+)"', cell).group(1)


@pytest.mark.parametrize(
    ("log_line", "expected"),
    [
        ("|  https://blue-river-1234.trycloudflare.com  |", "https://blue-river-1234.trycloudflare.com"),
        ('failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel"', None),
    ],
)
def test_tunnel_regex_ignores_api_host(code_cells: list[str], log_line: str, expected: str | None) -> None:
    m = re.search(tunnel_pattern(code_cells), log_line)
    assert (m.group(0) if m else None) == expected


def load_fit(code_cells: list[str], files: dict[str, int], blobs: dict[str, dict]):
    """Exec the notebook's fit() against an in-memory fake of the Hugging Face Hub."""
    tree = ast.parse(python_only(code_cells[0]))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fit")

    class FakeApi:
        def model_info(self, model_id, files_metadata):
            return SimpleNamespace(siblings=[SimpleNamespace(rfilename=k, size=v) for k, v in files.items()])

    def fake_hf_hub_download(model_id, filename):
        return filename

    def fake_open(name, *a, **k):
        return io.StringIO(json.dumps(blobs[name]))

    ns = {"json": json, "HfApi": FakeApi, "GPU_UTIL": 0.90, "OVERHEAD_GB": 2.0,
          "hf_hub_download": fake_hf_hub_download, "open": fake_open}
    exec(compile(ast.Module([fn], []), "fit", "exec"), ns)
    return ns["fit"]


STANDARD_CFG = {"num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
                "num_key_value_heads": 2, "max_position_embeddings": 32768}


def test_fit_sums_only_indexed_shards(code_cells: list[str]) -> None:
    files = {"model-00001-of-00002.safetensors": 3_000_000_000, "model-00002-of-00002.safetensors": 1_000_000_000,
             "consolidated.safetensors": 4_000_000_000, "model.safetensors.index.json": 100, "config.json": 10}
    blobs = {"model.safetensors.index.json": {"weight_map": {"a": "model-00001-of-00002.safetensors",
                                                             "b": "model-00002-of-00002.safetensors",
                                                             "c": "model-00001-of-00002.safetensors"}},
             "config.json": STANDARD_CFG}
    weights_gb, _, _ = load_fit(code_cells, files, blobs)("m", 16.0)
    assert weights_gb == pytest.approx(4.0)


def test_fit_ignores_subfolder_weights_and_falls_back_to_bin(code_cells: list[str]) -> None:
    fit = load_fit(code_cells, {"model.safetensors": 2_000_000_000, "onnx/model.safetensors": 9_000_000_000,
                                "config.json": 10}, {"config.json": STANDARD_CFG})
    assert fit("m", 16.0)[0] == pytest.approx(2.0)
    fit_bin = load_fit(code_cells, {"pytorch_model.bin": 5_000_000_000, "config.json": 10},
                       {"config.json": STANDARD_CFG})
    assert fit_bin("m", 16.0)[0] == pytest.approx(5.0)


def test_fit_kv_cache_mla_vs_standard_and_no_fit(code_cells: list[str]) -> None:
    files = {"model.safetensors": 1_000_000_000, "config.json": 10}
    std = load_fit(code_cells, files, {"config.json": STANDARD_CFG})("m", 16.0)
    assert std[1] == 2 * 2 * 2 * 16 * 2  # K+V * layers * kv_heads * head_dim * fp16 bytes
    mla_cfg = {"num_hidden_layers": 2, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "max_position_embeddings": 8192}
    mla = load_fit(code_cells, files, {"config.json": mla_cfg})("m", 16.0)
    assert mla[1] == 2 * (512 + 64) * 2 and mla[2] == 8192
    huge = load_fit(code_cells, {"model.safetensors": 40_000_000_000, "config.json": 10}, {"config.json": STANDARD_CFG})
    assert huge("m", 16.0)[2] is None
