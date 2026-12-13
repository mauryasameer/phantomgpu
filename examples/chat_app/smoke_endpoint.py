"""Smoke-test the Colab-hosted model from this laptop.

Usage:  set -a; source examples/chat_app/.env; set +a; python examples/chat_app/smoke_endpoint.py "your prompt"
"""

import json
import os
import sys
import time
import urllib.request

BASE_URL = os.environ["COLAB_BASE_URL"].rstrip("/")
API_KEY = os.environ["COLAB_API_KEY"]


def call(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(body).encode() if body else None,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)


model = call("/models")["data"][0]["id"]
prompt = sys.argv[1] if len(sys.argv) > 1 else "In one sentence, what GPU are you running on?"

start = time.perf_counter()
out = call("/chat/completions", {
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 256,
})
elapsed = time.perf_counter() - start

tokens = out["usage"]["completion_tokens"]
print(f"model: {model}")
print(out["choices"][0]["message"]["content"])
print(f"\n{tokens} tokens in {elapsed:.1f}s ({tokens / elapsed:.1f} tok/s incl. network)")
