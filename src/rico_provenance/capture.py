"""Verify external RICO fits and retain the prediction evidence as VIPER artifacts."""

import hashlib
import io
import json
import re
import zipfile

import numpy as np
from viper.config import BuildConfig
from viper.stages import StageContext, build


def _verify_arrays(raw: bytes, name: str) -> None:
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        for split, n in (("tune", 82), ("hold", 272)):
            values = arrays[split]
            if values.shape != (n, 5000) or not np.isfinite(values).all():
                raise ValueError(f"{name}: invalid {split} predictions")
            if len(set(arrays[split + "_names"].tolist())) != n:
                raise ValueError(f"{name}: duplicate identifiers")


def _digests(receipt: bytes) -> dict[str, str]:
    digests = {}
    for line in receipt.decode().splitlines():
        sha, file = line.split()
        if not re.fullmatch("[0-9a-f]{64}", sha) or file in digests:
            raise ValueError(line)
        digests[file] = sha
    return digests


def _checked(archive: zipfile.ZipFile, name: str, file: str, sha: str) -> bytes:
    raw = archive.read(name + "/" + file)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"{name}: {file}")
    return raw


@build(config=BuildConfig)
def capture(context: StageContext[BuildConfig]) -> None:
    payload = context.input_file("fits").read_bytes()
    inventory = json.loads(context.input_file("inventory").read_bytes())
    if hashlib.sha256(payload).hexdigest() != inventory["sha256"]:
        raise ValueError("Evidence bundle changed")
    results = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name, metadata in inventory["fits"].items():
            worker, arm, seed_dir = name.split("/")
            seed = int(seed_dir.removeprefix("b_"))
            if seed not in (123464, 123465, 123466) or not arm.endswith("_G"):
                raise ValueError(name)
            receipt = archive.read(name + "/receipt.sha")
            digests = _digests(receipt)
            data = {
                file: json.loads(_checked(archive, name, file, digests[file]))
                for file in ("replay.json", "spec.json", "training.json")
            }
            train = data["training.json"]
            spec = data["spec.json"]
            replay = data["replay.json"]
            if {
                train["seed"],
                spec["seed"],
                replay["seed"],
                spec["config"]["seed"],
            } != {seed}:
                raise ValueError(f"{name}: seed")
            if (
                train["HOLD_outcome_access"] is not False
                or train["selected_epoch"] != 16
            ):
                raise ValueError(f"{name}: training scope")
            if train["selection"]["rule"] != "fixed_epoch_16" or replay["epoch"] != 16:
                raise ValueError(f"{name}: selection")
            _verify_arrays(
                _checked(archive, name, "predictions.npz", digests["predictions.npz"]),
                name,
            )
            checkpoint, filename = (
                archive.read(name + "/checkpoint.sha").decode().split()
            )
            if filename != "checkpoint.tar" or not re.fullmatch(
                "[a-f0-9]{64}", checkpoint
            ):
                raise ValueError(name)
            results[name] = dict(
                worker=worker,
                condition=arm,
                seed=seed,
                checkpoint=metadata,
                checkpoint_sha256_declared=checkpoint,
                files=digests,
                receipt_sha256=hashlib.sha256(receipt).hexdigest(),
                input_manifest=spec["manifest"],
                patches=spec["patches"],
                driver=spec["driver"],
                tune=replay["tune"],
            )
    if not results:
        raise ValueError("Empty evidence")
    context.outputs["evidence"].write_bytes(payload)
    context.outputs["ledger"].write_text(
        json.dumps(
            dict(
                scope="External training; VIPER verified receipt-bound predictions and training metadata. Checkpoint hashes are producer declarations.",
                bundle_sha256=inventory["sha256"],
                fits=results,
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )
