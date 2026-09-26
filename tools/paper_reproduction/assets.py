"""Acquire only the published single-line K562 assets and preserve their source hashes."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import subprocess
import zipfile
from pathlib import Path
import requests
import torch


def checksum(path: Path, algorithm: str = "sha256") -> str:
    """Hash file bytes without reading a large archive into memory."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    """Download author archives, check provider checksums, and record the native environment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cache = args.root / "TxPert/cache"
    cache.mkdir(parents=True, exist_ok=True)
    response = requests.get("https://zenodo.org/api/records/15420279", timeout=60)
    response.raise_for_status()
    record = response.json()
    (args.out / "zenodo_record.json").write_text(json.dumps(record, indent=2))
    files = []
    for entry in record["files"]:
        if entry["key"] not in {"Readme.md", "checkpoints.zip", "K562_single_cell_line.zip"}:
            continue
        destination = cache / entry["key"]
        algorithm, expected = entry["checksum"].split(":", 1)
        valid = destination.exists() and checksum(destination, algorithm) == expected
        if not valid:
            temporary = destination.with_suffix(destination.suffix + ".part")
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--max-time", "1200", "--continue-at", "-", "--output", str(temporary), entry["links"]["self"]], check=True)
            if checksum(temporary, algorithm) != expected:
                raise ValueError("Provider checksum mismatch: " + entry["key"])
            temporary.replace(destination)
        if destination.suffix == ".zip":
            with zipfile.ZipFile(destination) as archive:
                for member in archive.infolist():
                    target = (cache / member.filename).resolve()
                    if not target.is_relative_to(cache.resolve()):
                        raise ValueError("Unsafe archive member")
                archive.extractall(cache)
        files.append({"name": entry["key"], "bytes": destination.stat().st_size,
                      "sha256": checksum(destination), "provider_checksum": entry["checksum"]})
        print("ASSET_READY", entry["key"], flush=True)
    from gspp.models.txpert import TxPert
    from gspp.data.datamodule import PertDataModule
    from gspp.data.graphmodule import GSPGraph
    from gspp.predictor import PertPredictor
    payload = {"ready": True, "host": platform.node(), "python": platform.python_version(),
               "torch": torch.__version__, "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(), "archives": files,
               "cache_files": [{"path": str(p.relative_to(cache)), "bytes": p.stat().st_size}
                               for p in cache.rglob("*") if p.is_file()],
               "source": subprocess.check_output(["git", "-C", str(args.root / "TxPert"), "rev-parse", "HEAD"], text=True).strip()}
    for checkpoint in (cache / "checkpoints").glob("*gat*.ckpt"):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        payload.setdefault("checkpoints", {})[checkpoint.name] = {
            "epoch": saved.get("epoch"), "global_step": saved.get("global_step"),
            "hparams": repr(saved.get("hyper_parameters")),
            "state_shapes": {k: list(v.shape) for k, v in saved["state_dict"].items()}}
    (args.out / "bootstrap.json").write_text(json.dumps(payload, indent=2))
    print("BOOTSTRAP_COMPLETE", json.dumps({k: v for k, v in payload.items() if k not in {"cache_files", "checkpoints"}}), flush=True)


if __name__ == "__main__":
    main()
