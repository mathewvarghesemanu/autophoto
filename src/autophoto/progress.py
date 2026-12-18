"""What the processor is doing right now, for the macOS app's status bar.

Written atomically to state_dir/progress.json on every change (a few hundred
bytes; at most a few writes per photograph). Purely informational: nothing reads it back to make decisions.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

FILE = "progress.json"


class Progress:
    def __init__(self, state_dir: Path):
        self.path = state_dir / FILE
        self._lock = threading.Lock()
        self._state = {"phase": "idle", "done": 0, "total": 0, "current": []}

    def phase(self, phase: str, total: int = 0) -> None:
        with self._lock:
            self._state = {"phase": phase, "done": 0, "total": total, "current": []}
            self._write()

    def start(self, path: Path | str) -> None:
        with self._lock:
            self._state["current"].append(str(path))
            self._write()

    def finish(self, path: Path | str) -> None:
        with self._lock:
            cur = self._state["current"]
            if str(path) in cur:
                cur.remove(str(path))
            self._state["done"] += 1
            self._write()

    def idle(self) -> None:
        self.phase("idle")

    def _write(self) -> None:
        data = {**self._state, "current": list(self._state["current"]), "pid": os.getpid(),
                "updated_at": time.time()}
        tmp = self.path.with_name(f".{FILE}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(data))
            os.replace(tmp, self.path)
        except OSError:
            pass   # never let the status bar break processing


def read(state_dir: Path) -> dict | None:
    """The last progress written by a process that is still alive."""
    try:
        data = json.loads((state_dir / FILE).read_text())
        os.kill(int(data["pid"]), 0)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return data
