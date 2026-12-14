"""Local chat UI for models on a Colab GPU (and optionally a local Ollama).

The browser talks only to this server on 127.0.0.1; this server adds the API key
and forwards to the chosen backend, streaming tokens back. Backends are re-read
from examples/chat_app/.env, the environment, and the phantomgpu serve endpoint record.

Run:  python examples/chat_app/chat_app.py   then open http://127.0.0.1:7860
"""

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).parent
PORT = 7860
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("chat_app")


@dataclass(frozen=True)
class Backend:
    base_url: str
    api_key: str = field(repr=False)
    model: str | None = None


def read_env() -> dict[str, str]:
    """Values from .env, overridden by real environment variables."""
    env = {}
    path = HERE / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip()
    return {**env, **os.environ}


def serve_backend() -> Backend | None:
    configured = os.environ.get("PHANTOMGPU_HOME")
    directory = Path(configured).expanduser() if configured else Path.home() / ".config" / "phantomgpu"
    try:
        record = json.loads((directory / "endpoints.json").read_text(encoding="utf-8"))
        base_url, api_key, model = record["base_url"], record["api_key"], record["model"]
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if all(isinstance(value, str) and value for value in (base_url, api_key, model)):
        return Backend(base_url.rstrip("/"), api_key, model)
    return None


def backends() -> dict[str, Backend]:
    env = read_env()
    found = {}
    colab = env.get("COLAB_BASE_URL", "")
    if colab and "xxxx" not in colab:
        found["Colab GPU"] = Backend(colab.rstrip("/"), env.get("COLAB_API_KEY", ""))
    elif not colab and (served := serve_backend()) is not None:
        found["Colab GPU (phantomgpu serve)"] = served
    if env.get("LOCAL_BASE_URL"):
        found["Local"] = Backend(env["LOCAL_BASE_URL"].rstrip("/"), env.get("LOCAL_API_KEY", ""))
    return found


def upstream(base_url: str, api_key: str, path: str, body: bytes | None = None, timeout: int = 600):
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


class ComputeMeter:
    """Estimate remaining Colab compute units.

    Colab has no public balance API, so this starts from COLAB_UNITS_BALANCE (copied
    from Colab's Resources panel) and burns COLAB_UNITS_PER_HOUR only while the Colab
    backend answers. Entering a new balance in .env restarts the estimate from it.
    """

    INTERVAL_S = 60

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance: float | None = None
        self.burned = 0.0
        self.online = False
        self.last: float | None = None

    def tick(self) -> dict:
        env = read_env()
        try:
            balance = float(env["COLAB_UNITS_BALANCE"])
            rate = float(env["COLAB_UNITS_PER_HOUR"])
            full = float(env.get("COLAB_UNITS_MONTHLY") or balance)
        except (KeyError, ValueError):
            return {"configured": False}
        online = False
        colab = backends().get("Colab GPU")
        if colab:
            try:
                with upstream(colab.base_url, colab.api_key, "/models", timeout=8):
                    online = True
            except (urllib.error.URLError, TimeoutError):
                pass
        now = time.monotonic()
        with self.lock:
            if balance != self.balance:
                self.balance, self.burned = balance, 0.0
            elif online and self.online and self.last is not None:
                self.burned += rate * (now - self.last) / 3600
            self.online, self.last = online, now
            remaining = max(balance - self.burned, 0.0)
        return {
            "configured": True,
            "remaining": round(remaining, 2),
            "full": full,
            "rate": rate,
            "online": online,
            "hours_left": round(remaining / rate, 1) if rate else None,
        }

    def run(self) -> None:
        while True:
            self.tick()
            time.sleep(self.INTERVAL_S)


meter = ComputeMeter()


class Handler(BaseHTTPRequestHandler):
    def _local_hosts(self) -> tuple[str, str]:
        port = self.server.server_address[1]
        return f"127.0.0.1:{port}", f"localhost:{port}"

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0] not in self._local_hosts():
            self.send_error(403)
            return False
        return True

    def _json(self, obj: dict, code: int = 200) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/":
            page = (HERE / "chat.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
        elif self.path == "/api/models":
            result = []
            for name, backend in backends().items():
                entry = {"name": name, "host": urlparse(backend.base_url).netloc, "models": []}
                if backend.model is not None:
                    entry["models"] = [backend.model]
                else:
                    try:
                        with upstream(backend.base_url, backend.api_key, "/models", timeout=8) as resp:
                            entry["models"] = [m["id"] for m in json.load(resp)["data"]]
                    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError) as exc:
                        log.warning("%s models request failed: %s", name, exc)
                        entry["error"] = str(exc)
                result.append(entry)
            self._json({"backends": result})
        elif self.path == "/api/compute":
            self._json(meter.tick())
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/api/chat":
            self.send_error(404)
            return
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            self.send_error(415)
            return
        local_origins = {f"http://{host}" for host in self._local_hosts()}
        if any(origin not in local_origins for origin in self.headers.get_all("Origin", [])):
            self.send_error(403)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        target = backends().get(body.pop("backend", ""))
        if target is None:
            self._json({"error": "unknown backend"}, 400)
            return
        body["stream"] = True
        try:
            resp = upstream(target.base_url, target.api_key, "/chat/completions", json.dumps(body).encode())
        except (urllib.error.URLError, TimeoutError) as exc:
            log.warning("chat request failed: %s", exc)
            self._json({"error": str(exc)}, 502)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with resp:
            for line in resp:
                self.wfile.write(line)
                self.wfile.flush()

    def log_message(self, fmt: str, *args) -> None:
        log.info(fmt, *args)


if __name__ == "__main__":
    for name, backend in backends().items():
        log.info("backend %s: %s", name, backend.base_url)
    threading.Thread(target=meter.run, daemon=True).start()
    log.info("open http://127.0.0.1:%d", PORT)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
