# Tasks

## Done
- [x] Colab vLLM + tunnel notebook with model picker
- [x] Local chat UI with Colab/Ollama backends and compute bar
- [x] Fix review findings: chat app (origin check, streaming guards, picker state, per-backend errors, meter parsing)
- [x] Fix review findings: notebook (API key check, HF_TOKEN access error, restart-safe server/tunnel cells, tunnel URL regex, weight-size double count)
- [x] Spike: create/run/delete Colab GPU runtimes via the Colab API with our own OAuth client
- [x] v0.2: package scaffold, core interfaces, and repo moves (`notebooks/`, `examples/chat_app/`)
- [x] v0.2: OAuth setup wizard, client-secret validation, and `login`
- [x] v0.2: owned-runtime journal with file locking and orphan cleanup
- [x] v0.2: Colab API v1beta provider with cleanup, token refresh, kernel execution, and file transfers
- [x] v0.2: `resolve_device` for local and Colab devices
- [x] v0.2: attached job runner with project packing, heartbeat watchdog, and `--max-hours` cap
- [x] v0.2: CLI (`setup`, `login`, `gpus`, `ps`, `rm`, `run`)
- [x] v0.2: opt-in live Colab tests and self-stop measurement script
- [x] v0.2: documentation (`README.md`, `CHANGELOG.md`)
- [x] v0.2 release (release workflow, `VERSION` bump to `0.2.0`, tag, PyPI publish)
- [x] v0.3: `phantomgpu serve` (local OpenAI-compatible LLM relay over the Jupyter kernel channel)

## Backlog
- [ ] v0.3.0 release
- [ ] `meerax` hook (`OpenAIProvider` with `base_url`)
- [ ] Runtime self-delete (owner decision pending)
- [ ] v0.4: detached jobs (`--detach`, `attach`, `fetch`)
