"""Concise Actions output; preserve unfiltered orchestration output as an artifact."""

from __future__ import annotations

import io
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import TextIO, override


class ProgressStream(io.TextIOBase):
    def __init__(self, display: TextIO, archive: TextIO) -> None:
        self.display, self.archive = display, archive
        self.pending = ""
        self.seen = set()
        self.started = time.monotonic()
        self.lock = threading.RLock()

    @override
    def write(self, value: str) -> int:
        with self.lock:
            self.archive.write(value)
            self.pending += value
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                self.line(line)
        return len(value)

    def line(self, line: str) -> None:
        if line.lstrip().startswith("viper gcs "):
            phase = None
            if "phase=upload_start" in line:
                if "/training_record/" in line:
                    phase = "Training finished; preserving the selected checkpoint."
                elif "/invocations/evaluate_response.yaml" in line:
                    phase = (
                        "Evaluating diagnostic HOLD at the TUNE-selected checkpoint."
                    )
            if phase is not None and phase not in self.seen:
                self.seen.add(phase)
                self.display.write(
                    f"[{time.monotonic() - self.started:.0f}s] {phase}\n"
                )
            return
        self.display.write(line + "\n")
        self.display.flush()

    @override
    def flush(self) -> None:
        with self.lock:
            if not self.archive.closed:
                self.archive.flush()
            self.display.flush()


@contextmanager
def concise_console(path: str | Path) -> Iterator[None]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as archive:
        stream = ProgressStream(sys.stdout, archive)
        try:
            with redirect_stdout(stream):
                yield
        finally:
            if stream.pending:
                stream.line(stream.pending)
                stream.pending = ""
            stream.flush()
