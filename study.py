import json

from viper import api, execution
from viper.artifact_values import Readable
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build


def load(value: Readable) -> bytes:
    with value.open() as f:
        return f.read()


@build(config=BuildConfig)
def record(context: StageContext[BuildConfig]) -> None:
    """Persist the exact signed experiment specification."""
    context.outputs["receipt"].write_bytes(context.input_file("design").read_bytes())


def main() -> None:
    spec = stage(
        record,
        stage_id="protocol",
        inputs=(input("design", path="design.json", data_role=DataRole.TRAIN),),
        outputs={
            "receipt": output(
                relative_path="protocol.json", loader=load, data_role=DataRole.TRAIN
            )
        },
    )
    result = execution.run(
        plan(stage=spec, seed=1221, output="receipt", framework="numpy")
    )
    print(result.status, result.path, flush=True)
    print(api.verify_run(run=result.path).run_id)


if __name__ == "__main__":
    main()
