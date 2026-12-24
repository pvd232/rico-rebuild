"""Verify the new routing experiment rejects incomplete or changed source evidence."""

import hashlib
import io
import json
import tarfile
import zipfile

import pytest

from rico.experiments.p7_relative_routing import COMMIT, block
from rico.experiments.p7_relative_routing_score import (
    SOURCES,
    read_packet,
    verify_source,
)


def test_decoder_block_preserves_method_body() -> None:
    text = "    def effective_weight(self):\n        return 1\n    @override\n    def forward(self):\n        return 2\n    @torch.no_grad()\n"
    assert (
        block(text, "    def effective_weight(", "    @torch.no_grad()")
        == "    def effective_weight(self):\n        return 1\n    def forward(self):\n        return 2\n"
    )


def source_snapshot(*, changed: bool) -> tuple[bytes, dict[str, str]]:
    """Construct exact source identities without depending on a private archive."""
    trial = {"routing_commit": COMMIT}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, key in SOURCES.items():
            raw = name.encode()
            trial[key] = hashlib.sha256(raw).hexdigest()
            archive.writestr(
                name, b"changed" if changed and name == "decoder.py" else raw
            )
        archive.writestr("trial.json", json.dumps(trial))
    return stream.getvalue(), trial


def test_verified_source_snapshot_and_changed_decoder() -> None:
    raw, trial = source_snapshot(changed=False)
    verify_source(raw, trial)
    raw, trial = source_snapshot(changed=True)
    with pytest.raises(ValueError, match="source hash mismatch"):
        verify_source(raw, trial)


def test_packet_rejects_checkpoint() -> None:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        item = tarfile.TarInfo("model.pt")
        item.size = 1
        archive.addfile(item, io.BytesIO(b"x"))
    stream.seek(0)
    with pytest.raises(ValueError, match="model.pt"):
        read_packet(stream)
