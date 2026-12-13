#!/usr/bin/env python3
"""Measure how Colab GPU runtimes stop, idle and survive a proxy-token refresh.

Every mode creates a T4 runtime and spends compute units unless --dry-run is given.

  default          Start the phantomgpu watchdog with a 60 s stale heartbeat, send no heartbeats,
                   then poll GET /v1beta/runtimes every 60 s for up to 45 min and record when the
                   runtime disappears. --mechanism kill (default) uses the watchdog's self-stop
                   (kill -TERM every user process); --mechanism shutdown runs
                   `sudo -n shutdown -h now`, falling back to `kill -TERM 1`. Hard cap: 50 min.
  --idle-only      Measure how long a runtime with no kernel activity stays listed.
                   --keepalive none|getruntime|websocket runs one variant; without it all three run
                   one after another, each on its own runtime. Hard cap: 45 min per variant.
  --token-refresh  Keep one kernel websocket open past the first proxy token's expireTime, sending a
                   tiny execute_request every 5 min, and record whether it survives the refresh or
                   needs a reconnect. Hard cap: 70 min.

Each run deletes its runtime in a finally block and checks that it is gone. Tokens are never printed.
--dry-run runs the same control flow against the repository's FakeColab with compressed timings.
"""

import argparse
import json
import re
import signal
import sys
import tempfile
import textwrap
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from importlib import resources
from pathlib import Path, PurePosixPath
from threading import Event, Thread
from time import monotonic, sleep
from types import FrameType
from typing import Any
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

import requests
import websocket

from phantomgpu import connect, jobs
from phantomgpu.core.errors import NotLoggedIn, PhantomGPUError
from phantomgpu.journal import Journal
from phantomgpu.providers.colab import CLIENT_AGENT, ColabProvider, ColabRuntime

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))
try:
    # Only --dry-run needs the test fake; it ships with the repository, not with the package.
    from tests.fakes.colab import FakeColab
except ImportError:
    FakeColab = None

ACCELERATOR = "T4"
KEEPALIVES = ("none", "getruntime", "websocket")
MECHANISMS = ("kill", "shutdown")
WATCHDOG_STALE_S = 60
WATCHDOG_MAX_HOURS = 1.0
SHUTDOWN_COMMAND = "sudo -n shutdown -h now || kill -TERM 1"
PROXY_TOKEN_HEADER = "X-Colab-Runtime-Proxy-Token"
AGENT_HEADER = "X-Colab-Client-Agent"
DRY_RUN_TOKEN_LIFETIME_S = 1.0
DRY_RUN_REAP_AFTER_S = 0.5


@dataclass(frozen=True)
class Timing:
    """Seconds for every wait and cap, so the dry run can compress them."""

    poll_interval: float = 60
    self_stop_window: float = 45 * 60
    self_stop_cap: float = 50 * 60
    idle_cap: float = 45 * 60
    token_refresh_cap: float = 70 * 60
    execute_interval: float = 5 * 60
    refresh_before: float = 300
    cleanup_margin: float = 60
    kernel_timeout: float = 120


LIVE = Timing()
DRY_RUN = Timing(
    poll_interval=0.05, self_stop_window=2, self_stop_cap=3, idle_cap=2, token_refresh_cap=4,
    execute_interval=0.2, refresh_before=0.5, cleanup_margin=0.5, kernel_timeout=5,
)


@dataclass
class Result:
    mode: str
    runtime: str = "-"
    outcome: str = "not started"
    deleted: str = "-"
    notes: list[str] = field(default_factory=list)


class CapReached(BaseException):
    """Raised by the wall-clock alarm. A BaseException, so no `except Exception` can swallow it."""


def _fmt(seconds: float) -> str:
    return f"{seconds / 60:.1f} min" if abs(seconds) >= 60 else f"{seconds:.1f} s"


def _parse_time(text: str) -> float:
    # Python 3.10 accepts fractional seconds with three or six digits only.
    text = re.sub(r"\.(\d+)", lambda match: "." + match[1][:6].ljust(6, "0"), text).replace("Z", "+00:00")
    return datetime.fromisoformat(text).timestamp()


@contextmanager
def _hard_cap(seconds: float) -> Iterator[None]:
    def expire(signum: int, frame: FrameType | None) -> None:
        raise CapReached

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, max(seconds, 0.001))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _kernel_message(kind: str, content: dict[str, Any], session_id: str) -> dict[str, Any]:
    return {
        "header": {
            "msg_id": str(uuid4()), "msg_type": kind, "session": session_id, "username": CLIENT_AGENT,
            "date": datetime.now(timezone.utc).isoformat(), "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": content,
        "channel": "shell",
        "buffers": [],
    }


class KernelChannel:
    """One kernel websocket opened directly, so drops stay visible (ColabRuntime reconnects silently)."""

    def __init__(self, base: str, headers: dict[str, str], *, timeout: float) -> None:
        self._timeout = timeout
        self._session_id = str(uuid4())
        self._socket: websocket.WebSocket | None = None
        response = requests.post(
            f"{base}/api/kernels", headers=headers, json={}, timeout=timeout, allow_redirects=False
        )
        if not 200 <= response.status_code < 300:
            raise PhantomGPUError(f"Could not start a kernel (HTTP {response.status_code}).")
        self._kernel_id = response.json()["id"]
        self.connect(base, headers)

    def connect(self, base: str, headers: dict[str, str]) -> None:
        """(Re)open the websocket for the same kernel and session."""
        self.close()
        url = urlsplit(base)
        scheme = {"https": "wss", "http": "ws"}[url.scheme]
        query = urlencode({"session_id": self._session_id})
        self._socket = websocket.create_connection(
            f"{scheme}://{url.netloc}{url.path}/api/kernels/{self._kernel_id}/channels?{query}",
            header=headers, suppress_origin=True, timeout=self._timeout, redirect_limit=0,
        )
        self._request("kernel_info_request", {}, "kernel_info_reply", wait_idle=False)

    def _request(self, kind: str, content: dict[str, Any], reply_kind: str, *, wait_idle: bool) -> dict[str, Any]:
        if self._socket is None:
            raise websocket.WebSocketConnectionClosedException("The kernel websocket is closed.")
        message = _kernel_message(kind, content, self._session_id)
        self._socket.settimeout(self._timeout)
        self._socket.send(json.dumps(message))
        deadline = monotonic() + self._timeout
        reply, idle = None, not wait_idle
        while reply is None or not idle:
            self._socket.settimeout(max(0.01, deadline - monotonic()))
            data = self._socket.recv()
            if not data:
                raise websocket.WebSocketConnectionClosedException("The kernel websocket closed.")
            answer = json.loads(data)
            if answer.get("parent_header", {}).get("msg_id") != message["header"]["msg_id"]:
                continue
            channel, answer_kind = answer.get("channel"), answer["header"]["msg_type"]
            if channel == "shell" and answer_kind == reply_kind:
                reply = answer["content"]
            elif channel == "iopub" and answer_kind == "status" and answer["content"].get("execution_state") == "idle":
                idle = True
        return reply

    def execute(self, code: str) -> None:
        content = {
            "code": code, "silent": False, "store_history": False, "user_expressions": {}, "allow_stdin": False,
            "stop_on_error": True,
        }
        reply = self._request("execute_request", content, "execute_reply", wait_idle=True)
        if reply.get("status") != "ok":
            raise PhantomGPUError(f"Remote code failed ({reply.get('ename', 'error')}).")

    def alive(self) -> bool:
        """Drain pending messages without sending anything; False once the server has closed the socket."""
        if self._socket is None:
            return False
        try:
            self._socket.settimeout(0.05)
            while self._socket.recv():
                pass
        except (websocket.WebSocketTimeoutException, TimeoutError):
            return True
        except (websocket.WebSocketException, OSError):
            self.close()
            return False
        self.close()
        return False

    def close(self) -> None:
        socket, self._socket = self._socket, None
        if socket is not None:
            socket.shutdown()


def _runtime_connection(provider: ColabProvider, name: str) -> tuple[str, dict[str, str], float]:
    """GetRuntime: a fresh (base_url, headers, expire epoch). The headers hold the proxy token; never print them."""
    info = provider._get(f"/v1beta/{name}")["connectionInfo"]
    headers = {PROXY_TOKEN_HEADER: info["token"], AGENT_HEADER: CLIENT_AGENT}
    return info["url"].rstrip("/"), headers, _parse_time(info["expireTime"])


def watchdog_code(mechanism: str) -> str:
    """Kernel code that starts the uploaded watchdog detached, for the given self-stop mechanism."""
    remote = jobs.REMOTE_ROOT
    args = [
        f"{remote}/watchdog.py", "--heartbeat", jobs.HEARTBEAT, "--stale", str(WATCHDOG_STALE_S),
        "--max-hours", str(WATCHDOG_MAX_HOURS), "--pidfile", f"{remote}/job.pid",
    ]
    after = ""
    if mechanism == "shutdown":
        args.append("--no-self-stop")
        after = f"; {SHUTDOWN_COMMAND}"
    return textwrap.dedent(f"""\
        import shlex
        import subprocess
        import sys

        command = shlex.join([sys.executable, *{args!r}]) + {after!r}
        subprocess.Popen(
            ["nohup", "sh", "-c", command], start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        """)


def _start_watchdog(runtime: ColabRuntime, mechanism: str, timing: Timing) -> None:
    with resources.as_file(resources.files("phantomgpu.remote") / "watchdog.py") as script:
        runtime.upload(script, str(PurePosixPath(jobs.REMOTE_ROOT) / "watchdog.py"))
    with tempfile.TemporaryDirectory() as tmp:
        heartbeat = Path(tmp) / "heartbeat"
        heartbeat.write_text(str(time.time()))
        runtime.upload(heartbeat, jobs.HEARTBEAT)  # The only heartbeat: it goes stale after 60 s.
    base, headers = runtime.connection()
    channel = KernelChannel(base, headers, timeout=timing.kernel_timeout)
    try:
        channel.execute(watchdog_code(mechanism))
    finally:
        channel.close()


def _jupyter_status(runtime: ColabRuntime) -> str:
    try:
        base, headers = runtime.connection()
        response = requests.get(f"{base}/api/kernels", headers=headers, timeout=10, allow_redirects=False)
    except (PhantomGPUError, requests.RequestException) as exc:
        return f"jupyter {type(exc).__name__}"
    return f"jupyter HTTP {response.status_code}"


def _poll_until_gone(
    provider: ColabProvider, name: str, started: float, until: float, interval: float,
    observe: Callable[[float], str] | None = None,
) -> float | None:
    """Poll the runtime list; return seconds after `started` when `name` vanished, or None at `until`."""
    while True:
        elapsed = monotonic() - started
        detail = observe(elapsed) if observe is not None else ""
        try:
            listed = name in provider.list_runtimes()
            state = "listed" if listed else "GONE"
        except PhantomGPUError as exc:
            listed, state = True, f"list failed ({exc})"
        print(f"  {_fmt(elapsed):>9}  {state}  {detail}".rstrip(), flush=True)
        if not listed:
            return elapsed
        remaining = until - monotonic()
        if remaining <= 0:
            return None
        sleep(min(interval, remaining))


def _confirm_deleted(provider: ColabProvider, runtime: ColabRuntime) -> str:
    warning = f"warning: could not confirm that {runtime.name} is deleted; run: phantomgpu rm {runtime.name}"
    try:
        runtime.close()  # DELETE /v1beta/{name}; an already-missing runtime counts as deleted.
        remaining = provider.list_runtimes()
    except PhantomGPUError:
        print(warning, file=sys.stderr)
        return "UNKNOWN"
    if runtime.name in remaining:
        print(warning, file=sys.stderr)
        return "NO"
    return "yes"


def _with_runtime(
    provider: ColabProvider, cap: float, timing: Timing, result: Result, measure: Callable[[ColabRuntime, float], None]
) -> None:
    """Create a T4, run `measure` under a hard wall-clock cap and always delete the runtime.

    `measure` gets a soft deadline one cleanup margin before the alarm, and the alarm fires one cleanup
    margin before `cap`, so the DELETE in the finally block still completes within `cap`.
    """
    alarm = monotonic() + cap - timing.cleanup_margin
    runtime = None
    try:
        with _hard_cap(alarm - monotonic()):
            runtime = provider.runtime(ACCELERATOR)
            result.runtime = runtime.name
            print(f"[{result.mode}] created {runtime.name}", flush=True)
            measure(runtime, alarm - timing.cleanup_margin)
    except CapReached:
        result.outcome = f"stopped by the hard cap ({_fmt(cap)})"
    finally:
        if runtime is not None:
            result.deleted = _confirm_deleted(provider, runtime)


def _measure_self_stop(provider: ColabProvider, timing: Timing, mechanism: str, result: Result) -> None:
    def measure(runtime: ColabRuntime, deadline: float) -> None:
        _start_watchdog(runtime, mechanism, timing)
        started = monotonic()
        result.outcome = f"still listed after {_fmt(timing.self_stop_window)}"
        print(f"[{result.mode}] watchdog started (--stale {WATCHDOG_STALE_S}); polling", flush=True)
        statuses: list[str] = []

        def observe(elapsed: float) -> str:
            status = _jupyter_status(runtime)
            if statuses and status != statuses[-1]:
                result.notes.append(f"{status} at {_fmt(elapsed)}")
            statuses.append(status)
            return status

        until = min(deadline, started + timing.self_stop_window)
        gone = _poll_until_gone(provider, runtime.name, started, until, timing.poll_interval, observe)
        if gone is not None:
            result.outcome = f"gone {_fmt(gone)} after watchdog start"
        elif monotonic() < started + timing.self_stop_window:
            result.outcome = f"still listed after {_fmt(monotonic() - started)}"

    _with_runtime(provider, timing.self_stop_cap, timing, result, measure)


def _measure_idle(provider: ColabProvider, timing: Timing, keepalive: str, result: Result) -> None:
    def measure(runtime: ColabRuntime, deadline: float) -> None:
        started = monotonic()
        channel = None
        observe = None
        if keepalive == "websocket":
            base, headers = runtime.connection()
            channel = KernelChannel(base, headers, timeout=timing.kernel_timeout)

            def observe(elapsed: float) -> str:
                was_open = channel._socket is not None
                is_open = channel.alive()
                if was_open and not is_open:
                    result.notes.append(f"websocket closed by the server at {_fmt(elapsed)}")
                return "socket open" if is_open else "socket closed"
        elif keepalive == "getruntime":

            def observe(elapsed: float) -> str:
                try:
                    provider._get(f"/v1beta/{runtime.name}")
                except PhantomGPUError:
                    return "GetRuntime failed"
                return "GetRuntime ok"

        try:
            gone = _poll_until_gone(provider, runtime.name, started, deadline, timing.poll_interval, observe)
        finally:
            if channel is not None:
                channel.close()
        if gone is None:
            result.outcome = f"still listed after {_fmt(monotonic() - started)}"
        else:
            result.outcome = f"gone {_fmt(gone)} after creation"

    _with_runtime(provider, timing.idle_cap, timing, result, measure)


def _measure_token_refresh(provider: ColabProvider, timing: Timing, result: Result) -> None:
    def measure(runtime: ColabRuntime, deadline: float) -> None:
        started = monotonic()
        base, headers, expires = _runtime_connection(provider, runtime.name)
        first_expiry = monotonic() + expires - time.time()
        result.notes.append(f"first token expires {_fmt(first_expiry - started)} after start")
        channel = KernelChannel(base, headers, timeout=timing.kernel_timeout)
        end = min(deadline, first_expiry + 2 * timing.execute_interval)
        connections, refreshed, survived = 1, False, False
        first_drop: float | None = None
        try:
            while True:
                now = monotonic()
                if not refreshed and now >= first_expiry - timing.refresh_before:
                    _runtime_connection(provider, runtime.name)  # The GetRuntime refresh ColabRuntime would do.
                    refreshed = True
                    result.notes.append(f"token refreshed {_fmt(now - first_expiry)} relative to expiry")
                relative = now - first_expiry
                try:
                    channel.execute("1")
                    status = "ok" if connections == 1 else f"ok on connection {connections}"
                    survived = survived or (relative > 0 and connections == 1)
                except (websocket.WebSocketException, OSError) as exc:
                    if first_drop is None:
                        first_drop = relative
                    result.notes.append(f"websocket dropped {_fmt(relative)} relative to expiry")
                    base, headers, _ = _runtime_connection(provider, runtime.name)
                    channel.connect(base, headers)
                    connections += 1
                    channel.execute("1")
                    status = f"dropped ({type(exc).__name__}); reconnect ok"
                offset = ("+" if relative >= 0 else "-") + _fmt(abs(relative))
                print(f"  {_fmt(now - started):>9}  expiry {offset:>10}  {status}", flush=True)
                remaining = end - monotonic()
                if remaining <= 0:
                    break
                sleep(min(timing.execute_interval, remaining))
        finally:
            channel.close()
        if survived:
            result.outcome = "socket survived the token refresh (no reconnect needed)"
        elif first_drop is not None and first_drop >= -timing.refresh_before:
            result.outcome = f"needed a reconnect (first drop {_fmt(first_drop)} relative to expiry)"
        elif monotonic() < first_expiry:
            result.outcome = "inconclusive: stopped before the first token expired"
        else:
            result.outcome = "inconclusive: the socket dropped before the refresh window"

    _with_runtime(provider, timing.token_refresh_cap, timing, result, measure)


def _print_summary(results: list[Result], *, dry_run: bool) -> None:
    headers = ("mode", "runtime", "outcome", "deleted", "notes")
    rows = [(r.mode, r.runtime, r.outcome, r.deleted, "; ".join(r.notes) or "-") for r in results]
    widths = [max(len(row[i]) for row in (headers, *rows)) for i in range(len(headers))]
    print()
    print("Summary (dry run against FakeColab; timings are compressed)" if dry_run else "Summary")
    for row in (headers, tuple("-" * width for width in widths), *rows):
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())


def measure(args: argparse.Namespace, provider: ColabProvider, timing: Timing) -> int:
    """Run the selected mode; return 0 if every run finished and its runtime is confirmed deleted."""
    if args.token_refresh:
        plan = [(Result("token-refresh"), partial(_measure_token_refresh, provider, timing))]
    elif args.idle_only:
        variants = [args.keepalive] if args.keepalive else list(KEEPALIVES)
        plan = [(Result(f"idle ({v})"), partial(_measure_idle, provider, timing, v)) for v in variants]
    else:
        mechanism = args.mechanism or "kill"
        plan = [(Result(f"self-stop ({mechanism})"), partial(_measure_self_stop, provider, timing, mechanism))]

    results: list[Result] = []
    code = 0
    try:
        for result, run in plan:
            results.append(result)
            try:
                run(result)
            except PhantomGPUError as exc:
                result.outcome = f"failed: {exc}"
            except (websocket.WebSocketException, requests.RequestException, OSError) as exc:
                result.outcome = f"failed: {type(exc).__name__}"  # Messages may echo server responses.
            if result.outcome.startswith("failed") or result.deleted not in {"yes", "-"}:
                code = 1
                break  # Stop spending units once something is wrong.
    except KeyboardInterrupt:
        results[-1].outcome = "interrupted"
        code = 130
    finally:
        _print_summary(results, dry_run=args.dry_run)
    return code


def _reap(fake: Any, after: float, stop: Event) -> None:
    """Dry run only: remove fake runtimes `after` seconds after they appear, as Colab would reclaim them."""
    seen: dict[str, float] = {}
    while not stop.wait(0.02):
        try:
            names = list(fake.runtimes)
        except RuntimeError:  # The fake's handler threads changed the dict mid-copy; retry next tick.
            continue
        now = monotonic()
        expired = {name for name in names if now - seen.setdefault(name, now) >= after}
        if expired:
            # Swap in a new dict so handler threads iterating the old one never see it change size.
            fake.runtimes = {name: value for name, value in dict(fake.runtimes).items() if name not in expired}


@contextmanager
def _dry_run_provider(*, token_lifetime: float, reap_after: float | None) -> Iterator[ColabProvider]:
    # exec_real stays False: the fake kernel never executes code, so self-stop cannot touch this machine.
    fake = FakeColab(token_lifetime=token_lifetime)
    fake.start()
    stop = Event()
    reaper = Thread(target=_reap, args=(fake, reap_after, stop), daemon=True) if reap_after is not None else None
    try:
        with tempfile.TemporaryDirectory() as tmp, requests.Session() as session:
            if reaper is not None:
                reaper.start()
            yield ColabProvider(session, Journal(Path(tmp) / "runtimes.json"), api_base=fake.api_base)
    finally:
        stop.set()
        if reaper is not None:
            reaper.join()
        fake.stop()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--idle-only", action="store_true", help="measure idle lifetime")
    modes.add_argument("--token-refresh", action="store_true", help="measure websocket survival across a refresh")
    parser.add_argument("--mechanism", choices=MECHANISMS, help="self-stop mechanism (default mode only; kill)")
    parser.add_argument("--keepalive", choices=KEEPALIVES, help="idle variant (--idle-only only; default: all)")
    parser.add_argument("--dry-run", action="store_true", help="run against FakeColab; spends nothing")
    args = parser.parse_args(argv)
    if args.mechanism and (args.idle_only or args.token_refresh):
        parser.error("--mechanism applies only to the default self-stop mode")
    if args.keepalive and not args.idle_only:
        parser.error("--keepalive requires --idle-only")
    return args


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        if not args.dry_run:
            return measure(args, connect(), LIVE)
        if FakeColab is None:
            print("--dry-run needs the repository's tests/fakes package; run it from a phantomgpu checkout.",
                  file=sys.stderr)
            return 2
        token_lifetime = DRY_RUN_TOKEN_LIFETIME_S if args.token_refresh else 3600
        reap_after = None if args.token_refresh else DRY_RUN_REAP_AFTER_S
        with _dry_run_provider(token_lifetime=token_lifetime, reap_after=reap_after) as provider:
            return measure(args, provider, DRY_RUN)
    except NotLoggedIn:
        print("run: phantomgpu login", file=sys.stderr)
        return 3
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
