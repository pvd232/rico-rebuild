"""Repair only the 175 verified empty STRING rows, after archived scaling."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .neighbors import sha


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def correct(source: Path, availability: Path, destination: Path) -> None:
    assert (
        digest(availability)
        == "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9"
    )
    assert (
        digest(source)
        == "7dab1ba94a31e0e93893df8b750907ad81213156ca7d743eb924b985aa9688d0"
    )
    manifest = json.loads(source.with_name("manifest.json").read_text())
    assert not manifest["scope"]["hold_outcomes_in_training_inputs"]
    assert manifest["files"]["response_data"]["sha256"] == digest(source)
    a = np.load(availability)
    assert len(set(a["ids"].tolist())) == 2057
    missing = torch.from_numpy(~a["string"])
    assert [int(q.sum()) for q in missing.split([1703, 82, 272])] == [168, 2, 5]
    payload = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    data = payload["data"]
    before = data["identity"]
    assert before.shape == (2057, 112) and torch.equal(
        (before == before[missing][0]).all(1), missing
    )
    after = before.clone()
    after[missing] = 0
    assert (
        torch.equal(before[~missing], after[~missing])
        and not after[missing].count_nonzero()
    )
    data["identity"] = after
    destination.parent.mkdir(parents=True, exist_ok=True)
    assert not destination.exists()
    torch.save(payload, destination)
    meta = dict(
        input=digest(source),
        availability=digest(availability),
        hgnc_order=a["ids"].tolist(),
        corrected=sha(after),
        response_data=digest(destination),
        missing_by_split=[168, 2, 5],
    )
    manifest["files"]["response_data"].update(
        sha256=meta["response_data"], bytes=destination.stat().st_size
    )
    destination.with_name("manifest.json").write_text(json.dumps(manifest, indent=2))
    destination.with_name("correction.json").write_text(json.dumps(meta, indent=2))
    print(meta["corrected"], meta["response_data"])


if __name__ == "__main__":
    rel = Path("work/sensitivity/independent/response_data.pt")
    correct(Path("string") / rel, Path("availability.npz"), Path("corrected") / rel)
