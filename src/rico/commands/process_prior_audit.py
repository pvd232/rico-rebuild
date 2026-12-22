"""Run the deterministic VIPER process-prior source and coverage audit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import httpx
from pydantic import HttpUrl
from viper.authoring import StageDraft, plan
from viper.execution.results import RunExecutionResult
from viper.http import HttpRequestSpec
from viper.outputs import output
from viper.roles import DataRole
from viper.storage import workflow

from rico.commands.compute import execute_plan
from rico.commands.recover_model_sources import (
    BUCKET,
    CREDENTIAL,
    CachedReceipts,
    download_files,
    select_file,
)
from rico.plans.priors.process_prior_audit import (
    declare_process_prior_audit_experiment,
)

DEFAULT_MODEL_INPUTS = Path("configs/inputs/control_comparison_mil.json")
LEGACY_DEP_MAP = (
    "viper/pvd232/rico_rebuild/"
    "2915d95e38db8f8606f0349b3fe5378b51b0a319cca9ecaddba841202c03d727/"
    "experiments/depmap_24q4_external_relation/derived/depmap_relation.npz"
)
LEGACY_COMPLEX_PORTAL = (
    "viper/machina/rico/"
    "a65527a74d6c910d20f0047b20d9ff08d246c3faaa21e4402a61fc5ab304145d/"
    "experiments/prior_source_complex_portal/runs/canonical/"
    "01M2QJDR31A03W6867RZQ51H6C/artifacts/"
    "download_complex_portal_human_complexes/source/complex_portal/"
    "complex_portal_9606.tsv"
)


def _legacy_request(
    path: str,
    *,
    version: str,
    expected_bytes: int,
    expected_sha256: str,
) -> HttpRequestSpec:
    """Pin one exact legacy object under the authenticated bucket origin."""
    return HttpRequestSpec(
        url=HttpUrl(f"https://storage.googleapis.com/{BUCKET}/{path}"),
        version=version,
        expected_body_bytes=expected_bytes,
        expected_body_sha256=expected_sha256,
        credentials=CREDENTIAL,
    )


def _recovery_stage(root: Path) -> StageDraft:
    """Declare only the current artifacts required by the audit."""
    token = os.environ.get(CREDENTIAL.variable)
    if not token:
        raise ValueError(
            f"Set {CREDENTIAL.variable} to read the archived RICO source files"
        )
    pins = json.loads((root / DEFAULT_MODEL_INPUTS).read_bytes())
    selected_names = {
        "catalog": "catalog",
        "partitions": "partitions",
        "current_comparison_graph": "process",
    }
    with httpx.Client(
        headers={"Authorization": f"Bearer {token}"},
        timeout=60,
    ) as client:
        receipts = CachedReceipts(client)
        selected = {
            output_name: select_file(pins[pointer_name], receipts)
            for output_name, pointer_name in selected_names.items()
        }
    selected["complex_portal"] = (
        _legacy_request(
            LEGACY_COMPLEX_PORTAL,
            version="historical_current_2026_07_17",
            expected_bytes=5_292_514,
            expected_sha256=(
                "29d3aeec7ede35e8686de3cf73620b5871c3e68d7ca069385153a9b28e80012a"
            ),
        ),
        output(
            relative_path="complex_portal/complex_portal_9606.tsv",
            data_role=DataRole.BENCHMARK,
        ),
    )
    selected["depmap_relation"] = (
        _legacy_request(
            LEGACY_DEP_MAP,
            version="DepMap_24Q4_derived_relation",
            expected_bytes=150_721,
            expected_sha256=(
                "233492bdb9ea5652456c46c442c6189946e726d590be9e3ef44c428e9a79f348"
            ),
        ),
        output(
            relative_path="depmap/depmap_relation.npz",
            data_role=DataRole.BENCHMARK,
        ),
    )
    return download_files("recover_current_audit_inputs", selected)


def execute_process_prior_audit(
    root: Path,
    *,
    model_inputs: Path = DEFAULT_MODEL_INPUTS,
) -> RunExecutionResult:
    """Recover exact source artifacts and run the five audit stages on CPU."""
    if model_inputs != DEFAULT_MODEL_INPUTS:
        raise ValueError("The audit is pinned to the reviewed MIL input references")
    recovery = _recovery_stage(root)
    outputs = recovery.outputs
    study = declare_process_prior_audit_experiment(
        {
            "catalog": outputs["catalog"],
            "partitions": outputs["partitions"],
            "current_comparison_graph": outputs[
                "current_comparison_graph"
            ],
            "complex_portal": outputs["complex_portal"],
            "depmap_relation": outputs["depmap_relation"],
        },
        recovery_stages=(recovery,),
    )
    with workflow(root):
        return execute_plan(root, plan(experiment=study, framework="numpy"))


def summarize_result(root: Path, result: RunExecutionResult) -> dict[str, Any]:
    """Return the immutable run reference and terminal report path."""
    result_path = result.path if result.path.is_absolute() else root / result.path
    return {
        "status": result.status,
        "resolved_run": str(result_path.relative_to(root)),
        "reference": result.reference.model_dump(mode="json"),
        "audit_artifact": result.outputs["audit"].pointer.model_dump(mode="json"),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--model-inputs",
        type=Path,
        default=DEFAULT_MODEL_INPUTS,
    )
    return parser


def main() -> None:
    """Parse arguments, run the audit and print its immutable reference."""
    arguments = _parser().parse_args()
    root = arguments.root.resolve()
    result = execute_process_prior_audit(
        root,
        model_inputs=arguments.model_inputs,
    )
    print(json.dumps(summarize_result(root, result), sort_keys=True))


if __name__ == "__main__":
    main()
