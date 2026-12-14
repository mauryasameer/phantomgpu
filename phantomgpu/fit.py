import json
import os
from dataclasses import dataclass

from huggingface_hub import HfApi, hf_hub_download


@dataclass(frozen=True)
class FitResult:
    weights_gb: float
    kv_bytes_per_token: int
    max_model_len: int | None


def fit(model_id: str, gpu_gb: float, *, gpu_util: float = 0.90, overhead_gb: float = 2.0) -> FitResult:
    """Estimate model weight size, KV cache cost per token, and the largest context that fits."""
    token = os.getenv("HF_TOKEN", "").strip() or None
    info = HfApi(token=token).model_info(model_id, files_metadata=True)
    sizes = {file.rfilename: file.size or 0 for file in info.siblings}

    index = "model.safetensors.index.json"
    if index in sizes:
        with open(hf_hub_download(model_id, index, token=token), encoding="utf-8") as file:
            shards = set(json.load(file).get("weight_map", {}).values())
        weight_bytes = sum(sizes.get(name, 0) for name in shards)
    else:
        safetensors_bytes = sum(
            size for name, size in sizes.items() if "/" not in name and name.endswith(".safetensors")
        )
        weight_bytes = safetensors_bytes or sum(
            size for name, size in sizes.items() if "/" not in name and name.endswith(".bin")
        )
    weights_gb = weight_bytes / 1e9

    with open(hf_hub_download(model_id, "config.json", token=token), encoding="utf-8") as file:
        config = json.load(file)
    config = config.get("text_config", config)
    layers = config["num_hidden_layers"]
    if "kv_lora_rank" in config:
        kv_bytes_per_token = layers * (config["kv_lora_rank"] + config["qk_rope_head_dim"]) * 2
    else:
        head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
        kv_heads = config.get("num_key_value_heads", config["num_attention_heads"])
        kv_bytes_per_token = 2 * layers * kv_heads * head_dim * 2

    budget_gb = gpu_gb * gpu_util - weights_gb - overhead_gb
    token_budget = int(budget_gb * 1e9 / kv_bytes_per_token) if budget_gb > 0 else 0
    limit = min(token_budget, config.get("max_position_embeddings", 32768))
    max_model_len = next((length for length in (32768, 16384, 8192, 4096, 2048) if length <= limit), None)
    return FitResult(weights_gb, kv_bytes_per_token, max_model_len)
