"""Check in historical training evidence without executing training again."""
from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

from viper import execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.runs import ExternalRun
from viper.stages import StageContext, build


class _ArchiveMember:
    """Expose one declared archive member as a readable evidence file."""

    def __init__(self, archive: ZipFile, name: str):
        self.archive = archive
        self.name = name

    def open(self):
        """Open the original member without extracting it."""
        return self.archive.open(self.name)


@build(config=BuildConfig)
def checkin(context: StageContext[BuildConfig]) -> None:
    """Validate the record against the declared archive and publish it."""
    record = ExternalRun.model_validate_json(context.input_file("record").read_bytes())
    with context.input_file("evidence").open() as stream, ZipFile(stream) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate evidence archive member")
        record.verify_files({name: _ArchiveMember(archive, name) for name in names})
    context.outputs["record"].write_text(record.model_dump_json(indent=2) + "\n")


def main() -> None:
    """Check in each selected historical P7 fit using the usual verifier."""
    for original_id in ("P74", "P75", "P76"):
        record_path = f"experiments/p7_checkin/{original_id}.json"
        record = ExternalRun.model_validate_json(Path(record_path).read_bytes())
        check = stage(
            checkin,
            stage_id=f"p7_checkin_{original_id.lower()}",
            inputs=(
                input("record", path=record_path, data_role=DataRole.TEST),
                input("evidence", path=f"inputs/recovered/p7/{original_id}.zip", data_role=DataRole.TEST),
            ),
            outputs={"record": output(relative_path="record.json", data_role=DataRole.TEST)},
            file_access="declared",
        )
        result = execution.run(plan(stage=check, seed=record.seed, framework="numpy"))
        print(original_id, result.path, flush=True)


if __name__ == "__main__":
    main()
