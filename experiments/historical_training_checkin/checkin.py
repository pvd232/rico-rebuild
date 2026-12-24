"""Publish independently named historical records through the same VIPER stage verifier."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from viper import execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.runs import ExternalRun
from viper.stages import StageContext, build

from experiments.p7_checkin.checkin import _ArchiveMember

MANIFEST = "experiments/historical_training_checkin/reconciliation.json"
EVIDENCE = "inputs/recovered/historical_training/evidence.zip"


@build(config=BuildConfig)
def checkin(context: StageContext[BuildConfig]) -> None:
    """Verify individually named ExternalRun records and publish the captured evidence."""
    report = json.loads(context.input_file("manifest").read_bytes())
    records = {
        key: ExternalRun.model_validate(value)
        for key, value in report["checkins"].items()
    }
    if set(context.outputs) != {*records, "evidence"}:
        raise ValueError("check-in outputs differ from manifest")
    with context.input_file("evidence").open() as stream, ZipFile(stream) as archive:
        names = archive.namelist()
        expected = [item.path for record in records.values() for item in record.evidence]
        if len(names) != len(set(names)) or len(expected) != len(set(expected)) or set(names) != set(expected):
            raise ValueError("duplicate, missing, or unclaimed evidence members")
        for key, record in records.items():
            record.verify_files({item.path: _ArchiveMember(archive, item.path) for item in record.evidence})
            context.outputs[key].write_text(record.model_dump_json(indent=2) + "\n")
    with context.input_file("evidence").open() as stream, context.outputs["evidence"].open("wb") as target:
        shutil.copyfileobj(stream, target)


def main() -> None:
    report = json.loads(Path(MANIFEST).read_text())
    outputs = {
        key: output(relative_path=f"{key}.json", data_role=DataRole.TEST)
        for key in report["checkins"]
    }
    outputs["evidence"] = output(relative_path="evidence.zip", data_role=DataRole.TEST)
    declaration = stage(
        checkin,
        stage_id="historical_training_checkin",
        inputs=(
            input("manifest", path=MANIFEST, data_role=DataRole.TEST),
            input("evidence", path=EVIDENCE, data_role=DataRole.TEST),
        ),
        outputs=outputs,
        file_access="declared",
    )
    result = execution.run(plan(stage=declaration, output="evidence", framework="numpy"))
    print(result.path, flush=True)


if __name__ == "__main__":
    main()
