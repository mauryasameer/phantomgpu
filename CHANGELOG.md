# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning: [SemVer](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-15

### Added
- `phantomgpu serve` runs a local OpenAI-compatible endpoint backed by vLLM on a Colab GPU through the Jupyter kernel channel. The chat app discovers the local relay automatically.
- `phantomgpu.fit.fit()` estimates model weight size and KV cache cost, then selects the largest supported context size within the model's context limit and the estimated GPU memory budget.
- `huggingface_hub` is now a runtime dependency for model fit lookups.

### Fixed
- Colab's active-runtime limit now explains how to list and stop the existing runtime. Completed create operations surface Colab's error message with credentials redacted when it provides one for a non-capacity failure, except when the active-runtime limit applies.

## [0.2.0] - 2026-12-13

### Added
- Installable `phantomgpu` package (`pyproject.toml`, Python >= 3.10) with core interfaces (`ComputeProvider`, `Runtime`, `ColabDevice`, `ExecutionEvent`) and typed exceptions.
- OAuth desktop client setup, validation, and login (`phantomgpu/auth.py`, `setup` wizard with `--client-secret` shortcut, `login`, `0600` credential storage, automatic token refresh).
- Owned-runtime journal (`phantomgpu/journal.py`) with `fcntl.flock` locking, atomic writes, orphan detection, and automatic orphan cleanup on CLI commands.
- Colab API v1beta provider (`phantomgpu/providers/colab.py`) and `phantomgpu.connect()` with interrupt-safe runtime creation/deletion, retries with backoff, automatic proxy-token refresh, Jupyter kernel websocket execution, and file upload/download (100 MB cap).
- Device resolution (`phantomgpu.resolve_device`) for `auto`, `cpu`, `cuda`, `mps`, and `colab:<gpu>` without importing `torch` at import time.
- Attached job runner (`phantomgpu/jobs.py`) and remote watchdog (`phantomgpu/remote/watchdog.py`) with secret-excluding project packing, requirements installation, streamed output, `--fetch` artifact downloads, 60 s heartbeat checks, and `--max-hours` cap.
- `phantomgpu` CLI (`setup`, `login`, `gpus`, `ps`, `rm`, `run`) with consistent exit codes and `SIGTERM` handling.
- In-process fake Colab/Jupyter unit tests, opt-in live Colab test suite (`tests/live/test_live_colab.py`), and self-stop/idle/token-refresh measurement script (`scripts/measure_self_stop.py`).
- GitHub Actions CI matrix running `ruff` and `pytest` on Python 3.10 and 3.12.
- README hero banner (`docs/assets/hero.png`, plus a text-free variant).
- MIT license, PyPI metadata, and a tag-triggered release workflow (PyPI trusted publishing + GitHub Release).

### Changed
- Renamed the project from colab-gpu-bridge to phantomgpu.
- Moved `colab_serve_hf.ipynb` to `notebooks/` and moved the local chat app (`chat_app.py`, `chat.html`, `.env.example`, and `client_test.py` as `smoke_endpoint.py`) to `examples/chat_app/`.
- Rewrote `README.md` for the `phantomgpu` v0.2 package, CLI, and Python API.

### Fixed
- Chat app rejects requests with a foreign Host or Origin header, or without a JSON content type, so other websites can't spend GPU credits through it.
- One backend returning a malformed model list no longer breaks the whole model picker.
- A non-numeric `COLAB_UNITS_MONTHLY` no longer crashes the compute meter.
- Chat page ignores Enter while a reply is streaming, flags replies cut off before `[DONE]`, and keeps the selected model on refresh.
- Notebook refuses an empty `BRIDGE_API_KEY` (which would leave the public endpoint open) and handles an `HF_TOKEN` secret without notebook access.
- Re-running the server or tunnel cell now stops the previous process first, and readiness requires the new model to be listed.
- Tunnel URL detection ignores `api.trycloudflare.com` in error logs.
- Model fit check no longer double-counts weights in repos that ship several weight formats.

## [0.1.0] - 2026-12-13

### Added
- Colab notebook that serves a Hugging Face model with vLLM behind a cloudflared tunnel, with an API key from Colab secrets.
- Model picker that checks weight size and KV-cache cost against the attached GPU and sets the context length.
- Local chat UI (`chat_app.py`) that streams from Colab and local Ollama backends and keeps the API key server-side.
- Estimated Colab compute-unit bar.
- `client_test.py` smoke test for the endpoint.
