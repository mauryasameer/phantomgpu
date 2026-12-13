![phantomgpu: borrow a cloud GPU from your laptop](https://raw.githubusercontent.com/mauryasameer/phantomgpu/main/docs/assets/hero.png)

# phantomgpu

Run Python scripts, modules, and training jobs on Google Colab GPUs directly from your laptop terminal or Python code, using your existing Colab compute units without opening a browser notebook. `phantomgpu` provisions a GPU runtime through Google's Colab API, packs and uploads your project, streams stdout/stderr live, fetches the output paths you ask for, and deletes the runtime on exit so it never sits idle burning units.

## Requirements

- A Google account with Colab compute units (for example, a Google AI plan or Colab Pro)
- Python >= 3.10
- macOS or Linux

## Install

```bash
pip install phantomgpu
```

Or install the latest development version from GitHub:

```bash
pip install git+https://github.com/mauryasameer/phantomgpu
```

## One-time setup

Because `phantomgpu` is not a Google-verified OAuth app yet, sign-in uses a Google Cloud Desktop OAuth client.

1. Run the guided setup wizard:

   ```bash
   phantomgpu setup
   ```

   It opens the five Google Cloud / Auth Platform pages in order (create project, enable `colaboratory.googleapis.com`, configure Auth Platform, set audience to External and add yourself as a test user, create a **Desktop app** OAuth client and download its JSON). When you press Enter after the last step, it validates the newest `~/Downloads/client_secret_*.json` and installs it to `~/.config/phantomgpu/client_secret.json` with mode `0600`.

   **Friends shortcut:** if someone has added your Google account as a test user on their client and shared the JSON file with you, skip the console completely:

   ```bash
   phantomgpu setup --client-secret path/to/client_secret.json
   ```

2. Sign in to Colab:

   ```bash
   phantomgpu login
   ```

   This runs the local OAuth flow for the `https://www.googleapis.com/auth/colaboratory` scope and stores the refreshable token at `~/.config/phantomgpu/token.json` (`0600`). You can also pass `--client-secret FILE` directly to `phantomgpu login`, or override paths with `PHANTOMGPU_HOME` and `PHANTOMGPU_CLIENT_SECRET`.

## Usage

### List eligible GPUs

```bash
phantomgpu gpus
```

Prints the GPU accelerators eligible on your plan (for example `T4`, `L4`, `A100`, `G4`).

### Run a script or module on a Colab GPU

Put `phantomgpu` options **before** `ENTRY`, and pass arguments for your script after `--`:

```bash
# Run a script
phantomgpu run --gpu t4 train.py -- --epochs 5 --batch-size 64

# Run a Python module with custom requirements, excludes, and artifact fetching
phantomgpu run --gpu t4 -m \
  --requirements requirements-colab.txt \
  --exclude 'data/**' \
  --fetch outputs \
  malaria_detection.train -- --data-dir data/cell_images --output-dir outputs --epochs 2 --download
```

`phantomgpu run` options:

| Option | Default | Description |
|---|---|---|
| `--gpu GPU` | *(required)* | Accelerator name, case-insensitive (e.g. `t4`, `l4`, `a100`). |
| `--dir DIR` | `.` | Local project directory to pack and upload. |
| `-m`, `--module` | off | Run `ENTRY` as a Python module (`python -m ENTRY`) instead of a script path. |
| `--requirements FILE` | `<dir>/requirements.txt` if present | Pip requirements file to upload and install before running. May live outside `--dir`. |
| `--no-requirements` | off | Skip installing `<dir>/requirements.txt` even if it exists. |
| `--fetch PATH` | none | Repeatable. Download a file or directory from the job working directory into `./phantomgpu-out/`. |
| `--exclude GLOB` | none | Repeatable. Extra glob patterns to exclude from upload (added to the default excludes). |
| `--max-hours FLOAT` | `6.0` | Hard wall-clock limit enforced on the runtime by the watchdog. |
| `--shape SHAPE` | `SHAPE_STANDARD` | Colab runtime shape (e.g. `SHAPE_STANDARD`, `SHAPE_HIGHMEM`). |

### List and delete runtimes

```bash
# List active Colab runtimes and whether phantomgpu owns them
phantomgpu ps

# Delete a specific runtime by resource name (prompts if not in the phantomgpu journal)
phantomgpu rm runtimes/r-example

# Delete any orphaned attached runtimes left by crashed processes
phantomgpu rm --orphans
```

### Exit codes

- `0`: success (for `run`, the job's own exit code is passed through)
- `2`: invalid CLI usage
- `3`: not logged in (`run: phantomgpu login`)
- `4`: requested GPU is not eligible on your plan or has no capacity
- `5`: other `phantomgpu` or local file error
- `130`: interrupted (`Ctrl-C` or `SIGTERM`)

## Python API

Use `connect()`, `resolve_device()`, and the `runtime()` context manager directly in Python:

```python
import phantomgpu

device = phantomgpu.resolve_device("colab:t4")  # -> ColabDevice(accelerator="T4")
# Also supports "auto" (cuda -> mps -> cpu), "cpu", "cuda", and "mps".

client = phantomgpu.connect()
print("Eligible GPUs:", client.accelerators())

with client.runtime(device) as rt:
    rt.upload("train.py", "/content/job/train.py")
    for event in rt.run("!python /content/job/train.py"):
        if event.kind in {"stdout", "stderr"}:
            print(event.content["text"], end="")
    rt.download("/content/job/out/model.pt", "out/model.pt")
```

The `with` block always deletes the runtime on normal exit, exceptions, or `KeyboardInterrupt`.

## Safety: never leak a GPU

`phantomgpu` is built around ensuring a Colab runtime is never left silently burning compute units:

- **Owned-runtime journal:** before sending the create request, `phantomgpu` records the runtime in `~/.config/phantomgpu/runtimes.json` (mode `0600`, protected by `fcntl.flock` and atomic writes). Normal exit, exceptions, `Ctrl-C`, and `SIGTERM` all delete the runtime — even if interrupted mid-provisioning before the runtime name is returned.
- **Auto-cleanup of orphans on every command:** every command except `setup` and `login` reconciles the journal against Colab's active runtimes, prunes gone entries, and automatically deletes any attached runtime whose owning local process is no longer alive.
- **Heartbeat watchdog and `--max-hours`:** during `phantomgpu run`, your laptop uploads a heartbeat every 60 seconds. A detached watchdog on the runtime kills the job and stops user processes if the heartbeat is missing for 10 minutes (for example, if your laptop sleeps or disconnects) or when elapsed time reaches `--max-hours` (default `6.0`).
- **Secrets are never uploaded:** `phantomgpu run` skips symlinks and excludes these patterns by default (in addition to any `--exclude` globs you pass):
  `.git`, `.venv`, `venv`, `__pycache__`, `*.pyc`, `node_modules`, `.env`, `.env.*`, `client_secret*.json`, `token.json`, `*.pem`, `*.key`, `.DS_Store`.
  Your OAuth client secret and token stay on your laptop (`0600`) and are never sent to the runtime.

## Real results

Measured against a real Google Colab account:

- **Hello-world job on a T4:** start GPU, upload, run, stream output, fetch result, and delete GPU in **19 s** total.
- **Malaria_detection (ResNet-18, NIH cell images):**
  ```bash
  phantomgpu run --gpu t4 -m --requirements requirements-colab.txt --exclude 'data/**' --fetch outputs malaria_detection.train -- --data-dir data/cell_images --output-dir outputs --epochs 2 --download
  ```
  Downloaded the 350 MB dataset on Colab, trained 2 epochs, and returned `model.pt` + `metrics.json` in **2 min 39 s**, best validation accuracy **96.99%**.
- **Live test suite** (`PHANTOMGPU_LIVE=1 pytest tests/live -v`): **2 passed in 51 s**.

## Limitations

- **Beta API:** `phantomgpu` uses Google's documented Colab API (`colaboratory.googleapis.com/v1beta`), which is in beta and may change.
- **No real compute-unit balance:** only Colab's private API exposes the exact balance; `phantomgpu` does not call private endpoints.
- **Attached mode only:** jobs stop if your laptop sleeps or disappears (the watchdog ends the job after 10 minutes without a heartbeat). Detached jobs (`--detach`) are planned for v0.4.
- **No `serve` command yet:** `phantomgpu serve` (an OpenAI-compatible LLM endpoint) is planned for v0.3.
- **100 MB upload/download cap:** file transfers go through the Jupyter contents API and reject files larger than 100 MB. Exclude local datasets with `--exclude` and pull large datasets or weights inside the runtime (e.g. from Hugging Face Hub or a URL).
- **Bring your own OAuth client:** while the app is unverified, sign-in requires your own Google Cloud Desktop OAuth client (or a shared client where you are listed as a test user).

## No Google Cloud setup fallback

If you want to serve a Hugging Face LLM from a Colab GPU without creating a Google Cloud OAuth client, the original notebook and local chat UI are still included:

- [notebooks/colab_serve_hf.ipynb](https://github.com/mauryasameer/phantomgpu/blob/main/notebooks/colab_serve_hf.ipynb): runs vLLM behind a `cloudflared` tunnel with a GPU memory fit check and API key authentication.
- [examples/chat_app/](https://github.com/mauryasameer/phantomgpu/tree/main/examples/chat_app/): local streaming chat UI ([chat_app.py](https://github.com/mauryasameer/phantomgpu/blob/main/examples/chat_app/chat_app.py), [smoke_endpoint.py](https://github.com/mauryasameer/phantomgpu/blob/main/examples/chat_app/smoke_endpoint.py), [.env.example](https://github.com/mauryasameer/phantomgpu/blob/main/examples/chat_app/.env.example)) supporting Colab and local Ollama backends, plus an estimated compute-unit bar.

Note: this fallback exposes the notebook's model server through a `cloudflared` quick tunnel. Colab's FAQ lists "connecting to remote proxies" among restricted activities, so treat the tunnel as a grey area: keep it for short, personal sessions and stop the runtime when you are done. The upcoming `phantomgpu serve` (v0.3) is designed to reach the model through Colab's own runtime proxy instead, without a tunnel.

## Fair use

Colab's rules ([Colab FAQ](https://research.google.com/colaboratory/faq.html)) prohibit hosting web services for other users and connecting to remote proxies on all tiers. Use `phantomgpu` strictly for your own interactive compute, and only while your compute-unit balance is positive.
