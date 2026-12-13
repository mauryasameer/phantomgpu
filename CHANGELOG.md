# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Added
- README hero banner (`docs/assets/hero.png`, plus a text-free variant).

### Changed
- Renamed the project from colab-gpu-bridge to phantomgpu.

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
