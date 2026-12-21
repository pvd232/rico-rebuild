"""Supply the VIPER read interface to unit tests without starting a run."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


@dataclass(frozen=True)
class LocalInput:
    """Open each test file as a binary stream, as VIPER does for stage inputs."""

    path: Path

    def open(self) -> AbstractContextManager[BinaryIO]:
        return self.path.open("rb")

    def read_bytes(self) -> bytes:
        return self.path.read_bytes()

    def read_text(self, encoding: str = "utf-8") -> str:
        return self.path.read_text(encoding=encoding)
