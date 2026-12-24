"""Enroll the exact retained native FIT/TUNE bank without foreign path resolution."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from viper import execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.runs import ExternalRun
from viper.stages import StageContext, build

from rico.domain.mil.serialization import file_sha256
from rico.plans.model_inputs import write_references

# Original 2026-12-21 STRING112 source assembly. These exact blobs are retained
# in the approved content-addressed recovery store, not inferred local paths.
ORIGINAL = "01MACZBK01G64ZC0NK4RFPHM3T"
MANIFEST = "58def60f1bd821a2acb341e14ab7ef1e9b0698a8676718a89d98805d3301a8e6"
FILES = {
    "response_data": "response_data.pt",
    "dependency": "dependency.pt",
    "cell_pool": "cell_pool.pt",
    "tune_truth": "tune_truth.npz",
    "manifest": "manifest.json",
}
BLOBS = {
    "response_data": "92a676b7cabe2982bc0fa5eb55914ab0144bbd274996e59a34cd81ecad52fc8d",
    "dependency": "8b3c6ad5518d937a3a0789a092bb82a3392921eb9beb3747edae147da5d423fa",
    "cell_pool": "f5f75f42c3e950649c6b7b81d0d125206a21b5731d1dadb0dffcb1f43dd9819b",
    "tune_truth": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "manifest": MANIFEST,
}


@build(config=BuildConfig)
def checkin_bank(context: StageContext[BuildConfig]) -> None:
    """Verify retained native bank bytes and capture evidentiary source identities."""
    raw = context.input_file("manifest").read_bytes()
    manifest = json.loads(raw)
    if file_sha256(context.input_file("manifest")) != MANIFEST:
        raise ValueError("Original native manifest differs")
    if manifest["scope"]["hold_outcomes_in_training_inputs"] is not False:
        raise ValueError("Cannot enroll HOLD outcomes as model inputs")
    files = [
        dict(
            path=filename,
            sha256=BLOBS[name],
            bytes=len(raw) if name == "manifest" else manifest["files"][name]["bytes"],
        )
        for name, filename in FILES.items()
    ]
    record = ExternalRun.model_validate(
        {
            "original_id": f"rico/native_prepared_bank/{ORIGINAL}",
            "status": "succeeded",
            "config": {
                "source_run": ORIGINAL,
                "manifest_sha256": MANIFEST,
                "role": "FIT/TUNE prepared bank",
                "verification_scope": "exact retained bytes, not reconstructed original source execution",
                "storage": "gs://vp-7abedf2190d7f262fa7880e6b27ab921/viper/pvd232/rico_rebuild/blobs/",
            },
            "evidence": files,
        }
    )
    for name in BLOBS.keys() - {"manifest"}:
        if manifest["files"][name]["sha256"] != BLOBS[name]:
            raise ValueError("Original bank manifest member differs: " + name)
    record.verify_files(
        {filename: context.input_file(name) for name, filename in FILES.items()}
    )
    for name in FILES:
        with (
            context.input_file(name).open() as source,
            context.outputs[name].open("wb") as target,
        ):
            shutil.copyfileobj(source, target)
    context.outputs["record"].write_text(record.model_dump_json(indent=2) + "\n")


def recover(root: Path, location: Path) -> Path:
    """The operator hydrates exact existing content hashes before running this stage."""
    declaration = stage(
        checkin_bank,
        stage_id="recover_p7_native_bank",
        inputs={
            name: input(
                name, path=(location / filename).as_posix(), data_role=DataRole.TUNE
            )
            for name, filename in FILES.items()
        },
        outputs={
            **{
                name: output(relative_path=filename, data_role=DataRole.TUNE)
                for name, filename in FILES.items()
            },
            "record": output(relative_path="record.json", data_role=DataRole.TUNE),
        },
        file_access="declared",
        reuse="verified",
    )
    result = execution.run(
        plan(stage=declaration, output="response_data", framework="numpy"), root=root
    )
    path = result.path.parent / "model_inputs.json"
    write_references(path, {name: result.outputs[name].pointer for name in FILES})
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--bank", type=Path, required=True)
    args = parser.parse_args()
    if args.bank.is_absolute():
        parser.error("bank must be a declared path relative to the repository")
    print(recover(args.root.resolve(), args.bank), flush=True)


if __name__ == "__main__":
    main()
