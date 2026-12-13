# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Changed
- Renamed the project from colab-gpu-bridge to phantomgpu.

## [0.1.0] - 2026-12-13

### Added
- Colab notebook that serves a Hugging Face model with vLLM behind a cloudflared tunnel, with an API key from Colab secrets.
- Model picker that checks weight size and KV-cache cost against the attached GPU and sets the context length.
- Local chat UI (`chat_app.py`) that streams from Colab and local Ollama backends and keeps the API key server-side.
- Estimated Colab compute-unit bar.
- `client_test.py` smoke test for the endpoint.
