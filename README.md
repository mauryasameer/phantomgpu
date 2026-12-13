![phantomgpu: borrow a cloud GPU from your laptop](docs/assets/hero.png)

# phantomgpu

Run Hugging Face models on a Colab GPU (paid for by Google AI Pro compute units) and call them from apps on this laptop through an OpenAI-compatible API.

```
laptop app ──HTTPS + API key──▶ cloudflared tunnel ──▶ vLLM on Colab GPU ──▶ HF model (downloaded inside Colab)
```

## One-time setup

1. Generate a key: `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`
2. Colab → 🔑 Secrets: add `BRIDGE_API_KEY` = that key (and `HF_TOKEN` for gated models).
3. `cp .env.example .env` and set `COLAB_API_KEY` to the same key.

## Each session

1. Upload `colab_serve_hf.ipynb` to Colab (or open it from Drive), select a GPU runtime, edit `MODEL_ID`, run all.
2. Copy the printed `COLAB_BASE_URL` into `.env`.
3. Test: `set -a; source .env; set +a; python client_test.py "hello"`
4. **Done? Runtime → Disconnect and delete runtime.** Otherwise units keep draining.

## Local chat UI

`python chat_app.py` → http://127.0.0.1:7860. It streams replies, shows tok/s, and puts models from every configured backend in one picker, grouped by backend. The browser only talks to localhost, so the API key stays server-side.

Backends come from `.env`: **Colab GPU** (`COLAB_BASE_URL` + `COLAB_API_KEY`) and optionally **Local** (`LOCAL_BASE_URL`, e.g. Ollama). `.env` is re-read whenever you press ↻ in the UI, so after a new Colab session you paste the new URL into `.env` and press ↻. No restart needed.

### Compute bar

The bar under the header is an **estimate**, because Colab has no public balance API. In Colab, click the RAM/Disk meter (top right) → *View resources*, and copy into `.env`:

- `COLAB_UNITS_BALANCE`: your current balance. Re-enter it any time to reset the estimate.
- `COLAB_UNITS_PER_HOUR`: the burn rate for your current GPU.
- `COLAB_UNITS_MONTHLY` (optional): the full width of the bar.

Then press ↻. The app subtracts units only while the Colab backend answers, so a deleted runtime stops the countdown. It can drift from Colab's real number. Re-enter the balance at the start of each session.

## Model picker

The notebook's first code cell has a dropdown with suggested models (Qwen 3B–14B, GLM-4-9B, GLM-4.7-Flash-AWQ), or you can type any HF model ID. The cell reads the model's real weight size and KV-cache cost from the Hub, checks them against the GPU you're on, and sets the context length to fit. If the model can't fit, it stops and tells you to switch runtime.

| Model | T4 16GB | L4 24GB | A100 40GB |
|---|---|---|---|
| Qwen/Qwen2.5-3B-Instruct | 32k | 32k | 32k |
| Qwen/Qwen2.5-7B-Instruct | ✗ | 32k | 32k |
| zai-org/GLM-4-9B-0414 | ✗ | 16k | 32k |
| Qwen/Qwen2.5-14B-Instruct-AWQ | 8k | 32k | 32k |
| cyankiwi/GLM-4.7-Flash-AWQ-4bit | ✗ | ✗ | 32k |

## Using it from an app

Any OpenAI-compatible client works:

```python
from openai import OpenAI
client = OpenAI(base_url=os.environ["COLAB_BASE_URL"], api_key=os.environ["COLAB_API_KEY"])
client.chat.completions.create(model="Qwen/Qwen2.5-3B-Instruct", messages=[...])
```

## Limits — read before relying on this

- **Dev only, not production.** Runtimes die on idle timeout or after ~12h, the tab must stay open on Pro (no background execution), and the tunnel URL changes every session.
- **Colab rules** ([FAQ](https://research.google.com/colaboratory/faq.html)): "web service offerings not related to interactive compute" and "connecting to remote proxies" are disallowed on *all* runtimes. Keep this for your own interactive use; never point public users at it. Web-UI use is only allowed while your compute-unit balance is positive.
- **Endpoint is public behind the key.** Anyone with the URL + key can use your GPU. Don't commit `.env`; rotate the key if leaked.
- **Model sizing:** fp16 ≈ 2 GB per 1B params + KV cache. T4 (16 GB) → ≤3–4B; L4 (24 GB) → 7–8B; A100 → 14B.
- For batch jobs (training, evals, transcription) skip the tunnel: use the Colab MCP from Claude Code instead.
