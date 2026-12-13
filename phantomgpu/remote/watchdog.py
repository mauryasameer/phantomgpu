"""End an attached job when its client heartbeat expires or it reaches its time limit."""

import argparse
import logging
import os
import signal
import time
from pathlib import Path

_LOGGER = logging.getLogger(__name__)


def _kill_job(pidfile: Path) -> None:
    try:
        pid = int(pidfile.read_text())
        if pid > 1:
            os.killpg(pid, signal.SIGKILL)
    except (FileNotFoundError, ProcessLookupError):
        _LOGGER.info("No job process group is running.")


def _self_stop() -> None:
    uid, watchdog_pid = os.geteuid(), os.getpid()
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        pid = int(process.name)
        if pid in {1, watchdog_pid}:
            continue
        try:
            if process.stat().st_uid == uid:
                os.kill(pid, signal.SIGTERM)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            _LOGGER.warning("Could not stop process %d.", pid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heartbeat", type=Path, required=True)
    parser.add_argument("--stale", type=float, required=True)
    parser.add_argument("--max-hours", type=float, required=True)
    parser.add_argument("--pidfile", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--no-self-stop", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(filename=args.heartbeat.with_name("watchdog.log"), level=logging.INFO)
    stopped = args.stop_file or args.heartbeat.with_name(args.heartbeat.name + ".stop")
    started = time.monotonic()
    while not stopped.exists():
        elapsed = time.monotonic() - started
        try:
            heartbeat_age = time.time() - args.heartbeat.stat().st_mtime
        except FileNotFoundError:
            heartbeat_age = elapsed
        max_remaining = args.max_hours * 3600 - elapsed
        stale_remaining = args.stale - heartbeat_age
        if min(max_remaining, stale_remaining) <= 0:
            stopped.touch()
            reason = "max-hours limit reached" if max_remaining <= 0 else "heartbeat is stale"
            _LOGGER.info("Stopping job: %s.", reason)
            _kill_job(args.pidfile)
            if not args.no_self_stop:
                _self_stop()
            return
        time.sleep(min(1, max_remaining, stale_remaining))


if __name__ == "__main__":
    main()
