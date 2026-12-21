"""Remove Family64 at the file boundary before a worker can load the data.

The existing preparation contains a 112-column interaction block alongside
the legacy identity. Retain only interactions. Rebuild every proxy from new
annotation coordinates, including graph packs cached for inference.
"""

import json
import shutil
from pathlib import Path

import torch

from .step_init import check_prior
from .train import digest

BLOCKED = {
    "family",
    "proxy_family",
    "student_family",
    "family_target",
    "family_frame",
    "control_model",
    "control_family",
    "control",
    "keys",
}


def prepare() -> None:
    base = Path("work/sensitivity/R1_100")
    out = Path("raw/work/sensitivity/independent")
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((base / "manifest.json").read_text())
    check_prior(Path("work/priors.npz"))
    for name in ("dependency", "response_data", "cell_pool"):
        src = base / f"{name}.pt"
        dst = out / src.name
        info = manifest["files"][name]
        assert digest(src) == info["sha256"]
        if name == "cell_pool":
            shutil.copyfile(src, dst)
            continue
        payload = torch.load(src, map_location="cpu", weights_only=True)
        if name == "dependency":
            assert {"family", "family_frame", "family_target"} <= payload.keys()
            for key in BLOCKED:
                payload.pop(key, None)
            assert all(not x.count_nonzero() for x in payload["shift"].values())
        else:
            data = payload["data"]
            assert data["identity"].shape == (2057, 176)
            data["identity"] = data["identity"][:, 64:].clone()
            data["episodes"]["similarity"].zero_()
            for template in data["templates"].values():
                for pack in template["packs"]:
                    for key in ("seed", "text"):
                        pack[key].zero_()
        torch.save(payload, dst)
        info.update(sha256=digest(dst), bytes=dst.stat().st_size)
        del payload
    manifest["source_sha256"] = {
        "priors.npz": manifest["source_sha256"]["priors.npz"],
        "original_manifest": digest(base / "manifest.json"),
        "strip": digest(Path(__file__)),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest)


if __name__ == "__main__":
    prepare()
