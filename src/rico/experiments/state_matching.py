"""Matched response-centering and basis ablation on the verified FIT folds."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Literal, cast

import torch
from pydantic import Field
from viper import api, execution
from viper.artifacts import artifact_reference
from viper.authoring import StageInputDraft, input, plan, stage
from viper.cloud import PublicationTarget
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build
from viper.storage import load_storage_settings, workflow

from rico.commands.compute import GPU
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.fit_folds import SEEDS, validate_fold
from rico.domain.mil.inputs import (
    PreparedRegulatoryEpisodes,
    PreparedResponseData,
    load_tensor_input,
    read_manifest,
)
from rico.domain.mil.response64 import residual_inputs
from rico.domain.mil.serialization import file_sha256, tensor_sha256, tensor_tree
from rico.domain.mil.tensors import CellPoolPayload, DependencyState
from rico.domain.response_geometry import build_response_geometry
from rico.experiments.fit_retention import PREPARED, run_one
from rico.experiments.teacher_cohort import mean_pool, read_mean_references
from rico.stages.mil.published_fit import ATLAS_SHA, POPULATION_SHA

Arm = Literal["global_fixed_basis", "global_refit_basis"]
ARMS: tuple[Arm, ...] = ("global_fixed_basis", "global_refit_basis")
SOURCE = ("population_responses", "residual_atlas")
BANK = ("response_data", "dependency", "manifest")


class StateMatchingConfig(BuildConfig):
    fold: int = Field(ge=0, le=2)
    arm: Arm
    ot_basis_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    published_count: int = Field(ge=0)
    additional_count: int = Field(ge=0)


def response_diagnostics(
    response: torch.Tensor, basis: torch.Tensor, original_basis: torch.Tensor
) -> dict[str, Any]:
    """Compare both frames in the same gene coordinates."""
    reconstructed = (response @ basis) @ basis.T
    errors = (response - reconstructed).square().mean(1).sqrt()
    singular = torch.linalg.svdvals(original_basis.double().T @ basis.double())
    return dict(
        population_reconstruction_rms=float(errors.square().mean().sqrt()),
        population_reconstruction_median=float(errors.median()),
        basis_overlap_mean_cosine=float(singular.mean()),
        basis_overlap_min_cosine=float(singular.min()),
        basis_overlap_cosines=singular.cpu().tolist(),
    )


@build(config=StateMatchingConfig)
def prepare_global_bank(context: StageContext[StateMatchingConfig]) -> None:
    """Change only the response-dependent bank, preserving the original axes."""
    start = time.monotonic()
    config = context.config
    manifest = read_manifest(context.input_file("manifest"))
    scope = manifest["scope"]
    if (
        scope.get("fit_fold") != config.fold
        or scope.get("original_tune_hold_outcomes_access") is not False
        or scope.get("hold_outcomes_in_training_inputs") is not False
        or scope.get("original_fold_fit") is not None
        or file_sha256(context.input_file("population_responses")) != POPULATION_SHA
        or file_sha256(context.input_file("residual_atlas")) != ATLAS_SHA
    ):
        raise ValueError("State-matching source or original full FIT bank differs")
    payload = load_tensor_input(
        "response_data", context.input_file("response_data"), manifest
    )
    original = load_tensor_input(
        "dependency", context.input_file("dependency"), manifest
    )
    fields = payload["data"]
    perts = fields["perturbations"]
    count = validate_fold(perts, config.fold)
    if config.published_count + config.additional_count != len(perts["fit"]):
        raise ValueError("Matched cohort count differs")
    basis = original["basis"]
    if tensor_sha256(basis) != config.ot_basis_sha256:
        raise ValueError("Frozen OT response basis differs")
    membership = PerturbationSplitOrder(
        fit=tuple(perts["fit"]), tune=tuple(perts["tune"]), hold=tuple(perts["hold"])
    )
    geometry = build_response_geometry(
        context.input_file("population_responses"),
        None,
        membership,
        device="cuda",
        global_atlas=context.input_file("residual_atlas"),
        basis_override=basis if config.arm == "global_fixed_basis" else None,
    )
    if (
        geometry.perturbations != membership.fit
        or geometry.gene_ids.tolist() != fields["gene_ids"]
        or geometry.global_proof is None
    ):
        raise ValueError("Global response geometry axes differ")
    state = cast(dict[str, Any], geometry.state)
    new_basis = state["basis"]
    if (
        config.arm == "global_fixed_basis"
        and tensor_sha256(new_basis) != config.ot_basis_sha256
    ):
        raise ValueError("Fixed-basis arm changed its basis")
    # FIT targets are the same historical global-control profiles in every arm.
    responses = fields["fit_truth"].clone()
    torch.testing.assert_close(
        state["memory"], responses @ new_basis, atol=1e-6, rtol=1e-6
    )
    bank, reliability = residual_inputs(
        context.input_file("residual_atlas"),
        perts["fit"],
        fields["gene_ids"],
        responses,
        new_basis,
    )
    state["off_basis"] = dict(bank=bank, reliability=reliability)
    # Identity, control conditioning and priors are held constant exactly.
    for name in ("family", "control", "shift"):
        state[name] = original[name]
    if not torch.equal(fields["identity"][:, :64], state["family"]):
        raise ValueError("Fixed annotation identity differs")
    fields["episodes"]["values"] = state["graph_values"]
    fields["episodes"]["similarity"] = torch.zeros_like(
        fields["episodes"]["similarity"]
    )
    graph = PreparedRegulatoryEpisodes(fields["episodes"])
    fields["templates"] = {
        split: dict(
            roots=q,
            hidden=None,
            values=None,
            pack_chunk=64,
            packs=[graph.prepare_dynamic(block) for block in q.split(64)],
        )
        for split, q in fields["episodes"]["roots"].items()
    }
    centered = responses - responses.mean(0)
    fields["response_deltas"] = responses
    fields["normalized_responses"] = (
        centered / centered.square().mean().sqrt().clamp_min(1e-8)
    )
    fields["gene_mse_scale"] = state[
        "memory"
    ].square().mean() / responses.square().mean().clamp_min(1e-12)
    PreparedResponseData.from_payload(payload)
    pool = cast(
        CellPoolPayload,
        tensor_tree(
            dict(
                values=geometry.cell_values,
                offsets=geometry.cell_offsets,
                farthest=geometry.farthest,
            )
        ),
    )
    collapsed = mean_pool(pool)
    torch.save(tensor_tree(payload), context.outputs["response_data"])
    torch.save(tensor_tree(cast(DependencyState, state)), context.outputs["dependency"])
    torch.save(tensor_tree(collapsed), context.outputs["cell_pool"])
    proof = geometry.global_proof
    diagnostics = dict(
        arm=config.arm,
        fold=config.fold,
        fit=perts["fit"],
        outer_count=count,
        basis_sha256=tensor_sha256(new_basis),
        ot_basis_sha256=config.ot_basis_sha256,
        reliability_median=float(state["reliability_raw"].median()),
        off_basis_reliability_median=float(reliability.median()),
        **proof,
        **response_diagnostics(responses, new_basis, basis),
        preparation_seconds=time.monotonic() - start,
        preparation_peak_vram_bytes=torch.cuda.max_memory_allocated(),
    )
    context.outputs["diagnostics"].write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False) + "\n"
    )
    manifest["files"].update(
        {
            k: dict(
                sha256=file_sha256(context.outputs[k]),
                bytes=context.outputs[k].stat().st_size,
            )
            for k in ("response_data", "dependency", "cell_pool")
        }
    )
    scope.update(
        retention_arm=config.arm,
        state_matching_arm=config.arm,
        teacher_observation="repeated_fit_population_mean",
        published_count=config.published_count,
        additional_count=config.additional_count,
        global_residual_sha256=proof["global_residual_sha256"],
        global_control_mean_sha256=proof["global_control_mean_sha256"],
        ot_basis_sha256=config.ot_basis_sha256,
        source_manifest_sha256=file_sha256(context.input_file("manifest")),
    )
    context.outputs["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")


def prepare(
    root: Path,
    fold: int,
    arm: Arm,
    refs: Path,
    source: Path,
    compatibility: Path,
    scores: Path,
) -> dict[str, StageInputDraft]:
    packet = json.loads(compatibility.read_text())
    bindings, config = read_mean_references(root, fold, "mean_full", refs)
    if (
        packet["fold"] != fold
        or packet["source_manifest_sha256"]
        != json.loads(refs.read_text())["refs"]["manifest"]["sha256"]
    ):
        raise ValueError("Matched A control compatibility receipt differs")
    declaration = stage(
        prepare_global_bank,
        stage_id=f"prepare_state_matching_{fold}_{arm}",
        config=StateMatchingConfig(
            fold=fold,
            arm=arm,
            ot_basis_sha256=packet["basis_sha256"],
            published_count=config.published_count,
            additional_count=config.additional_count,
        ),
        inputs={
            **{k: bindings[k] for k in BANK},
            **{
                k: input(
                    k,
                    path=(source / name).relative_to(root).as_posix(),
                    data_role=DataRole.TUNE,
                )
                for k, name in (
                    ("population_responses", "population_responses.npz"),
                    ("residual_atlas", "residual_atlas.h5ad"),
                )
            },
        },
        outputs={
            k: output(
                relative_path=k
                + (".json" if k in ("manifest", "diagnostics") else ".pt"),
                data_role=DataRole.TUNE,
            )
            for k in (
                "response_data",
                "dependency",
                "cell_pool",
                "manifest",
                "diagnostics",
            )
        },
        reuse="verified",
        file_access="declared",
    )
    result = execution.run(
        plan(
            stage=declaration,
            output="response_data",
            framework="torch",
            compute=GPU,
            seed=123465,
        ),
        root=root,
    )
    checked = api.verify_run(run=result.path)
    if result.status != "succeeded" or checked.status != "ok":
        raise RuntimeError("State-matching bank did not verify")
    scores.mkdir(parents=True, exist_ok=True)
    diagnostic = result.outputs["diagnostics"]
    path = scores / f"fold{fold}_{arm}_geometry.json"
    path.write_bytes(diagnostic.read_bytes())
    ptr = diagnostic.pointer
    ref = artifact_reference(ptr.run, ptr.artifact, root=root)
    (scores / f"fold{fold}_{arm}_geometry_receipt.json").write_text(
        json.dumps(
            dict(
                run_id=checked.run_id,
                pointer=ptr.model_dump(mode="json"),
                sha256=ref.sha256,
                bytes=ref.bytes,
            ),
            indent=2,
        )
        + "\n"
    )
    print("STATE_MATCHING_BANK", fold, arm, checked.run_id, flush=True)
    bindings.update(
        {
            k: cast(StageInputDraft, result.outputs[k])
            for k in ("response_data", "dependency", "cell_pool", "manifest")
        }
    )
    return bindings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(3), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--compatibility", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    target = PublicationTarget(
        repository=load_storage_settings(root).repository,
        destination=dict(owner="pvd232", workspace="rico_rebuild"),
    )
    packet = json.loads(args.compatibility.read_text())
    with workflow(root, targets=(target,)):
        bindings = prepare(
            root,
            args.fold,
            args.arm,
            args.refs.resolve(),
            args.source.resolve(),
            args.compatibility.resolve(),
            args.scores.resolve(),
        )
        assert set(PREPARED) <= bindings.keys()
        for seed in SEEDS:
            run_one(
                root,
                bindings,
                args.fold,
                args.arm,
                seed,
                args.scores,
                study_prefix="state_matching",
                matched_control=packet["controls"][str(seed)],
            )


if __name__ == "__main__":
    main()
