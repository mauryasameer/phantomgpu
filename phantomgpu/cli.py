import argparse
import logging
import signal
import sys
import webbrowser
from pathlib import Path
from types import FrameType

from oauthlib.oauth2 import OAuth2Error
from requests import RequestException

from phantomgpu import auth, connect, jobs, serve
from phantomgpu.core.errors import GPUUnavailable, NotLoggedIn, PhantomGPUError
from phantomgpu.core.interfaces import ExecutionEvent
from phantomgpu.journal import Journal, JournalEntry
from phantomgpu.providers.colab import ColabProvider


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phantomgpu", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)

    setup = commands.add_parser("setup", help="Set up a Google OAuth client", allow_abbrev=False)
    setup.add_argument("--client-secret", type=Path, metavar="FILE")
    login = commands.add_parser("login", help="Sign in to Colab", allow_abbrev=False)
    login.add_argument("--client-secret", type=Path, metavar="FILE")
    commands.add_parser("gpus", help="List eligible GPUs")
    commands.add_parser("ps", help="List Colab runtimes and their owners")

    rm = commands.add_parser("rm", help="Delete a Colab runtime", allow_abbrev=False)
    target = rm.add_mutually_exclusive_group(required=True)
    target.add_argument("name", nargs="?", metavar="NAME")
    target.add_argument("--orphans", action="store_true", help="Delete all orphaned attached runtimes")

    run = commands.add_parser(
        "run", help="Run a Python job on a Colab GPU", allow_abbrev=False,
        epilog="Put options before ENTRY. Pass script arguments after --.",
    )
    run.add_argument("--gpu", required=True, type=str.upper, metavar="GPU")
    run.add_argument("--dir", type=Path, default=Path("."), metavar="DIR")
    run.add_argument("-m", "--module", action="store_true", help="Run ENTRY as a Python module")
    requirements = run.add_mutually_exclusive_group()
    requirements.add_argument("--requirements", type=Path, metavar="FILE")
    requirements.add_argument("--no-requirements", action="store_true")
    run.add_argument("--fetch", action="append", default=[], metavar="PATH")
    run.add_argument("--exclude", action="append", default=[], metavar="GLOB")
    run.add_argument("--max-hours", type=float, default=jobs.DEFAULT_MAX_HOURS)
    run.add_argument("--shape", default="SHAPE_STANDARD")
    run.add_argument("entry", metavar="ENTRY")
    run.add_argument("trailing", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)

    endpoint = commands.add_parser("serve", help="Serve a model on a Colab GPU", allow_abbrev=False)
    endpoint.add_argument("model_id", metavar="MODEL_ID")
    endpoint.add_argument("--gpu", required=True, type=str.upper, metavar="GPU")
    endpoint.add_argument("--port", type=int, default=8765)
    endpoint.add_argument("--max-model-len", type=int, metavar="N")
    endpoint.add_argument("--max-hours", type=float, default=jobs.DEFAULT_MAX_HOURS)
    return parser


def _setup(client_secret: Path | None) -> None:
    if client_secret is None:
        for instruction, url in auth.SETUP_STEPS:
            print(instruction)
            webbrowser.open(url)
            input("Press Enter to continue. ")
        downloads = Path.home() / "Downloads"
        candidates = (path for path in downloads.glob("client_secret_*.json") if path.is_file())
        client_secret = max(candidates, key=lambda path: path.stat().st_mtime_ns, default=None)
        if client_secret is None:
            raise PhantomGPUError("No client_secret_*.json was found in Downloads. Use setup --client-secret FILE.")
    try:
        auth.install_client_secret(client_secret.expanduser())
    except ValueError as exc:
        raise PhantomGPUError(str(exc)) from None


def _login(client_secret: Path | None) -> None:
    try:
        auth.login(client_secret=client_secret.expanduser() if client_secret is not None else None)
    except ValueError:
        raise PhantomGPUError("Could not load the OAuth desktop client. Run phantomgpu setup first.") from None
    except (OAuth2Error, RequestException):
        raise PhantomGPUError("Google OAuth sign-in failed.") from None


def _orphan_name(provider: ColabProvider, entry: JournalEntry) -> str | None:
    if entry.name is not None or entry.operation is None:
        return entry.name
    try:
        details = provider._get(f"/v1/{entry.operation}")
    except PhantomGPUError:
        return None
    return (details.get("metadata") or {}).get("runtime") or (details.get("response") or {}).get("name")


def _reconcile(provider: ColabProvider, journal: Journal) -> tuple[list[str], set[str]]:
    names = provider.list_runtimes()
    live = set(names)
    journal.prune(live)
    deleted = set()
    for entry in journal.orphans(live):
        if entry.mode != "attached":
            continue
        name = _orphan_name(provider, entry)
        if name is None:
            print("warning: an interrupted create may have left a runtime; check phantomgpu ps", file=sys.stderr)
            continue
        if name not in deleted:
            provider._delete(name)
            deleted.add(name)
            print(f"deleted orphaned runtime {name} (was burning compute units)")
        journal.remove_orphan(entry.request_id, name)
    return names, deleted


def _ps(names: list[str], deleted: set[str], journal: Journal) -> None:
    owned = {entry.name: entry for entry in journal.entries()}
    for name in names:
        entry = owned.get(name)
        if name in deleted:
            status = "ORPHAN (deleted)"
        elif entry is None:
            status = "not phantomgpu"
        elif entry.mode == "detached":
            status = f"owned (pid {entry.pid}, detached)"
        else:
            status = f"owned (pid {entry.pid}, alive)"
        print(f"{name}\t{status}")


def _rm(provider: ColabProvider, journal: Journal, name: str | None, deleted: set[str]) -> None:
    if name is None or name in deleted:
        return  # Reconciliation handles rm --orphans and already-deleted names.
    if not any(entry.name == name for entry in journal.entries()):
        try:
            answer = input(f"Delete {name}? It is not in the phantomgpu journal. [y/N] ")
        except EOFError:
            return
        if answer.strip().lower() not in {"y", "yes"}:
            return
    provider.delete_runtime(name)


def _stream(event: ExecutionEvent) -> None:
    if event.kind in {"stdout", "stderr"}:
        print(event.content["text"], end="", file=sys.stderr if event.kind == "stderr" else sys.stdout, flush=True)


def _run(provider: ColabProvider, options: argparse.Namespace, script_args: list[str]) -> int:
    root = options.dir.expanduser()
    requirements = options.requirements
    if requirements is not None:
        requirements = requirements.expanduser()
    elif not options.no_requirements and (root / "requirements.txt").is_file():
        requirements = root / "requirements.txt"

    with provider.runtime(options.gpu, shape=options.shape) as runtime:
        return jobs.run_job(
            runtime, root, options.entry, script_args, module=options.module, requirements=requirements,
            fetch=options.fetch, excludes=options.exclude, max_hours=options.max_hours, on_event=_stream,
        )


def _serve(provider: ColabProvider, options: argparse.Namespace) -> None:
    def ready(base_url: str, key: str) -> None:
        print(f"OpenAI base URL: {base_url}", flush=True)
        print(f"export PHANTOMGPU_API_KEY={key}", flush=True)

    logger = logging.getLogger(serve.__name__)
    handler = logging.StreamHandler(sys.stderr)
    previous_level, previous_propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        serve.serve(
            provider.runtime(options.gpu), options.model_id, port=options.port, max_model_len=options.max_model_len,
            max_hours=options.max_hours, on_ready=ready,
        )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    """Run a phantomgpu subcommand and return its exit code."""
    argv = sys.argv[1:] if argv is None else argv
    script_args: list[str] = []
    if argv[:1] == ["run"] and "--" in argv:
        separator = argv.index("--")
        argv, script_args = argv[:separator], argv[separator + 1:]

    parser = _parser()
    try:
        options = parser.parse_args(argv)
        if options.command == "run" and options.trailing:
            parser.error("put options before ENTRY and script arguments after --")
    except SystemExit as exc:
        return exc.code

    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        if options.command == "setup":
            _setup(options.client_secret)
        elif options.command == "login":
            _login(options.client_secret)
        else:
            provider = connect()
            journal = Journal()
            names, deleted = _reconcile(provider, journal)
            if options.command == "gpus":
                for gpu in provider.accelerators():
                    print(gpu)
            elif options.command == "ps":
                _ps(names, deleted, journal)
            elif options.command == "rm":
                _rm(provider, journal, options.name, deleted)
            elif options.command == "run":
                return _run(provider, options, script_args)
            elif options.command == "serve":
                _serve(provider, options)
        return 0
    except NotLoggedIn:
        print("run: phantomgpu login", file=sys.stderr)
        return 3
    except GPUUnavailable as exc:
        print(exc, file=sys.stderr)
        return 4
    except PhantomGPUError as exc:
        print(exc, file=sys.stderr)
        return 5
    except OSError as exc:
        print(exc.strerror or "Could not complete a local file operation.", file=sys.stderr)
        return 5
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
