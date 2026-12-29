"""Matched process gain controls on the pinned full FIT/TUNE bank."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from rico.commands.p7_process import preflight, run_arm
from rico.domain.mil.config import IdentityEncoder
from rico.experiments.p7_process_ablation import arm_config
from rico.stages.mil.config import MILTrainConfig


def control_config(
    identity: IdentityEncoder, enabled: bool, seed: int
) -> MILTrainConfig:
    """Change only identity and whether the shared process gain may move."""
    return MILTrainConfig.model_validate(
        {
            **arm_config("grouped").model_dump(mode="json"),
            "identity_encoder": identity,
            "program_enabled": enabled,
            "seed": seed,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("identity", choices=("prepared_family", "learned_g"))
    parser.add_argument("mode", choices=("enabled", "locked_zero"))
    parser.add_argument("--seed", type=int, default=123465)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model-inputs", type=Path, required=True)
    parser.add_argument("--intent", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    identity = cast(IdentityEncoder, args.identity)
    config = control_config(identity, args.mode == "enabled", args.seed)
    inputs, _ = preflight(root, "grouped", args.model_inputs, args.intent)
    if identity == "prepared_family":
        inputs = {
            k: v
            for k, v in inputs.items()
            if k not in {"annotations", "string_availability"}
        }
    if args.preflight:
        print(config.model_dump_json(), flush=True)
    else:
        print(
            run_arm(
                root,
                "grouped",
                inputs,
                config,
                experiment_id=f"p7_process_control_{identity}_{args.mode}",
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
