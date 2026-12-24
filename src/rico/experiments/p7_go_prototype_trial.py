"""One matched learned-G individual-state GO prototype contrast."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from rico.domain.mil.go_prototypes import MEMBERSHIP_SHA
from rico.domain.mil.serialization import file_sha256
from rico.experiments.p7_process_ablation import preflight, run_arm


@build(config=BuildConfig)
def enroll_membership(context: StageContext[BuildConfig]) -> None:
    """Bind the exact verified native incidence bytes, never regenerate the map."""
    artifact = context.input_file("membership")
    if file_sha256(artifact) != MEMBERSHIP_SHA:
        raise ValueError("Different GO prototype artifact")
    context.outputs["membership"].write_bytes(artifact.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "shared"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model-inputs", type=Path, required=True)
    parser.add_argument("--intent", type=Path, required=True)
    parser.add_argument("--membership", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    inputs, config = preflight(root, "identity", args.model_inputs, args.intent)
    if args.mode == "shared":
        if (
            args.membership is None
            or args.membership.is_absolute()
            or file_sha256(root / args.membership) != MEMBERSHIP_SHA
        ):
            raise ValueError("Shared arm requires exact repository-relative membership")
        declaration = stage(
            enroll_membership,
            stage_id="enroll_p7_go_membership",
            inputs={
                "membership": input(
                    "membership",
                    path=args.membership.as_posix(),
                    data_role=DataRole.TRAIN,
                )
            },
            outputs={
                "membership": output(
                    relative_path="membership.npz", data_role=DataRole.TRAIN
                )
            },
            file_access="declared",
            reuse="verified",
        )
        result = execution.run(
            plan(stage=declaration, output="membership", framework="torch"), root=root
        )
        if (
            result.status != "succeeded"
            or api.verify_run(run=result.path).status != "ok"
        ):
            raise RuntimeError("GO membership enrollment did not verify")
        inputs["go_membership"] = result.outputs["membership"]
    elif args.membership is not None:
        raise ValueError("Baseline must not contain the prototype artifact")
    print(
        run_arm(
            root,
            "identity",
            inputs,
            config,
            experiment_id=f"p7_go_prototype_{args.mode}",
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
