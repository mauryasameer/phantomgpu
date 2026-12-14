"""Execute cells in a single process for tests that need a persistent Jupyter namespace."""

import json
import sys
from contextlib import redirect_stderr, redirect_stdout

_channel = sys.stdout


def _send(event: dict) -> None:
    _channel.write(json.dumps(event) + "\n")
    _channel.flush()


class _Stream:
    def __init__(self, name: str) -> None:
        self.name = name

    def write(self, text: str) -> int:
        if text:
            _send({"name": self.name, "text": text})
        return len(text)

    def flush(self) -> None:
        pass


def main() -> None:
    namespace = {"__name__": "__main__"}
    for line in sys.stdin:
        status = 0
        try:
            source = json.loads(line)
            with redirect_stdout(_Stream("stdout")), redirect_stderr(_Stream("stderr")):
                exec(compile(source, "<cell>", "exec"), namespace)
        except (Exception, KeyboardInterrupt):
            status = 1
        _send({"status": status})


if __name__ == "__main__":
    main()
