"""Execute the 192D cluster-prob Hopfield pipeline across descriptor variants."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from viper import execution
from viper._cloud import ViperCloudDestination
from viper._source import RunFetcher
from viper.artifacts import ArtifactPointer, StageArtifactRef
from viper.authoring import (
    StageInputDraft,
    experiment,
    plan,
    replicate,
    run_artifact,
    variant,
)
from viper.authoring import input as viper_input
from viper.authoring import stage as viper_stage
from viper.benchmark import BenchmarkSpec, RunArtifactDraft, at_least, benchmark
from viper.cloud import ViperCloud
from viper.execution.results import RunResult
from viper.outputs import StageOutputs, output
from viper.references import (
    GcsFileRef,
    GcsStageResultSnapshotRef,
    GitFileRef,
    GitSource,
    HuggingFaceFileRef,
    LocalFileRef,
    ResolvedArtifactPointerRef,
    ResolvedRunRef,
    ViperCloudFileRef,
)
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)
from viper.serialization import parse_yaml_bytes
from viper.storage import LocalArtifactStore, load_storage_settings

from rico.artifact_loaders.path_file import load as load_path
from rico.commands.family64 import execute_stored_multiplex_family64
from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.experiments.cluster64_hopfield import (
    Cluster64HopfieldSources,
    declare_cluster64_hopfield_experiment,
)
from rico.experiments.ctrl19_holdout import declare_ctrl19_holdout_experiment
from rico.experiments.hopfield import HOLD_PEARSON_DELTA
from rico.experiments.response_targets import (
    declare_coefficient_targets_from_response_bundle_experiment,
    declare_response_target_base_from_bundle_experiment,
    declare_response_target_bundle_experiment,
)
from rico.paths import CanonicalWorkspacePaths as Paths
from rico.paths import require_canonical_input
from rico.stages.benchmark_inputs import publish_scoring_truth

DEFAULT_VARIANTS: tuple[str, ...] = (
    "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600",
)
DEFAULT_EXPERIMENT_ID = "k562_cluster64_hopfield_rotation_free_direct_whiten_scratch_centered_zscore_fit_only_mps_k1600"
DEFAULT_BENCHMARK_ID = (
    "cluster64_hopfield_rotation_free_direct_whiten_scratch_centered_zscore_mps_k1600"
)
DEFAULT_RESPONSE_TARGETS = Path(
    "experiments/rotation_free_response_targets/response_target_bundle.npz"
)
DEFAULT_RESPONSE_TARGETS_METADATA = Path(
    "experiments/rotation_free_response_targets/response_target_bundle.json"
)
EVALUATION_REPORT_PATH = Path(
    "artifacts/evaluate_hopfield/evaluation_report/hopfield/evaluation/pearson_delta.json"
)
RunSelection = str | Path
BenchmarkSpecSelection = str | Path


def _cloud_destination(root: Path) -> ViperCloudDestination:
    """Return the configured Viper cloud destination for this workspace."""
    destination = load_storage_settings(root).destination
    if not isinstance(destination, ViperCloudDestination):
        raise RuntimeError("cluster64 pipeline requires a Viper cloud destination")
    return destination


def _cloud_backed_reference(root: Path, result: RunResult) -> dict[str, Any]:
    """Return a verified cloud-backed reference for one terminal Viper run."""
    reference = result.reference
    return _cloud_backed_reference_from_ref(root, reference)


def _cloud_backed_reference_from_ref(
    root: Path, reference: ResolvedRunRef
) -> dict[str, Any]:
    """Return a verified cloud-backed reference from an immutable run reference."""
    if isinstance(
        reference.stored_at, (GcsFileRef, HuggingFaceFileRef, ViperCloudFileRef)
    ):
        return reference.model_dump(mode="json")
    if not isinstance(reference.stored_at, LocalFileRef):
        raise RuntimeError("cluster64 pipeline produced an unsupported run reference")
    promoted = execution.promote_run_to_cloud(root, reference, _cloud_destination(root))
    return promoted.model_dump(mode="json")


def _resolved_run_path(root: Path, selected: Path) -> Path:
    """Resolve a terminal Viper run record from a file or run directory."""
    path = selected if selected.is_absolute() else root / selected
    if path.is_dir():
        path = path / "resolved.yaml"
    if path.name != "resolved.yaml":
        raise ValueError(
            f"reused run must point to resolved.yaml or its directory: {path}"
        )
    return path


def _run_id_from_reference_text(selected: str) -> str:
    """Return the Viper run ID encoded in a path or cloud run reference."""
    normalized = selected.rstrip("/")
    reference_path = PurePosixPath(normalized)
    if reference_path.name == "resolved.yaml":
        return reference_path.parent.name
    return reference_path.name


def _run_id_from_reference(reference: ResolvedRunRef) -> str:
    """Return the Viper run ID encoded in a resolved run reference path."""
    stored_path = getattr(reference.stored_at, "path", None)
    if stored_path is None:
        raise ValueError("resolved run reference does not include a run path")
    return _run_id_from_reference_text(str(stored_path))


def _reuse_run_reference(
    root: Path, selected: RunSelection
) -> tuple[str, ResolvedRunRef, dict[str, Any]]:
    """Resolve one completed Viper run and return its ID, reference, and cloud ref."""
    selected_text = str(selected)
    if selected_text.startswith("viper://"):
        reference = execution.resolve_run_reference(root, selected_text)
        run_id = _run_id_from_reference_text(selected_text)
    else:
        path = _resolved_run_path(root, Path(selected_text))
        reference = execution.resolve_run_reference(root, path)
        run_id = path.parent.name
    return (
        run_id,
        reference,
        _cloud_backed_reference_from_ref(root, reference),
    )


def _run_artifact_from_pointer(
    root: Path,
    pointer: ResolvedArtifactPointerRef,
    *,
    path: str,
) -> RunArtifactDraft:
    """Resolve one stored artifact pointer as a benchmark run artifact."""
    raw = RunFetcher(root, LocalArtifactStore(root), "").read_verified(pointer)
    artifact_pointer = ArtifactPointer.model_validate(parse_yaml_bytes(raw))
    return run_artifact(
        artifact_pointer.run,
        artifact_pointer.artifact,
        path=path,
        data_role="benchmark",
    )


def _reuse_benchmark_inputs(
    root: Path, selected: BenchmarkSpecSelection
) -> tuple[RunArtifactDraft, RunArtifactDraft]:
    """Return fixed benchmark inputs from a committed benchmark specification."""
    path = Path(selected)
    spec_path = path if path.is_absolute() else root / path
    spec = BenchmarkSpec.model_validate(
        yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    )
    scoring_truth = spec.splits.get("scoring_truth")
    if scoring_truth is None:
        raise ValueError(f"benchmark spec is missing scoring_truth split: {spec_path}")
    return (
        _run_artifact_from_pointer(
            root,
            spec.test,
            path="inputs/benchmarks/cluster64_hopfield/test/global_control_scoring_truth.npz",
        ),
        _run_artifact_from_pointer(
            root,
            scoring_truth,
            path="inputs/benchmarks/cluster64_hopfield/splits/scoring_truth.npz",
        ),
    )


def _require_stored_multiplex_run(selected: RunSelection | None) -> RunSelection:
    """Require a stored family64 producer run before benchmark execution."""
    if selected is None:
        raise ValueError(
            "cluster64 benchmark requires --multiplex-run from "
            "rico.commands.family64 --multiplex so family64 priors are stored "
            "Viper artifacts, not inputs/regenerated local files"
        )
    return selected


def _gene_catalog_input(root: Path, selected: RunSelection | None) -> StageInputDraft:
    """Return the Hopfield gene catalog from a stored run or canonical file."""
    if selected is not None:
        _, reference, _ = _reuse_run_reference(root, selected)
        return run_artifact(
            reference,
            StageArtifactRef(
                stage_id="build_k562_gene_catalog",
                artifact_name="gene_catalog",
            ),
            path="inputs/identifiers/gene_catalog.json",
            data_role="training",
        )
    return require_canonical_input(root, "gene_catalog", Paths.GENE_CATALOG, "training")


def _ppi_spectral_input(root: Path, selected: RunSelection | None) -> StageInputDraft:
    """Return the Hopfield PPI spectral prior from a stored run or canonical file."""
    if selected is not None:
        _, reference, _ = _reuse_run_reference(root, selected)
        return run_artifact(
            reference,
            StageArtifactRef(
                stage_id="compress_ppi_spectral",
                artifact_name="ppi_spectral",
            ),
            path=str(Paths.PRIOR_PPI_SPECTRAL),
            data_role="training",
        )
    return require_canonical_input(
        root, "ppi_spectral", Paths.PRIOR_PPI_SPECTRAL, "training"
    )


def _family64_device(device_type: str) -> str:
    """Use the requested accelerator for source-prior graph builders."""
    return device_type if device_type in {"cuda", "mps"} else "cpu"


def _validate_multiplex_rebuild_plan(
    *,
    rebuild_multiplex_from_source_priors: bool,
    multiplex_run: RunSelection | None,
    ctrl19_run: RunSelection | None,
    response_bundle_run: RunSelection | None,
) -> None:
    """Reject mixed reuse plans that break source-prior lineage coherence."""
    if not rebuild_multiplex_from_source_priors:
        return
    if multiplex_run is not None:
        raise ValueError(
            "source-prior multiplex rebuild cannot also receive multiplex_run"
        )
    if ctrl19_run is not None or response_bundle_run is not None:
        raise ValueError(
            "source-prior multiplex rebuild cannot reuse ctrl19_run or "
            "response_bundle_run"
        )


def _run_directory(root: Path, result_path: Path) -> Path:
    """Return the local run directory containing one resolved run record."""
    return (
        result_path.parent if result_path.is_absolute() else root / result_path.parent
    )


def _find_pearson_delta_report(root: Path, result: RunResult) -> Path | None:
    """Find the Hopfield PearsonDelta report in the run tree or local VIPER store."""
    reports = sorted(_run_directory(root, result.path).glob("**/pearson_delta.json"))
    if reports:
        return reports[0]

    for stage in result.latest_attempt.resolved_stages:
        if stage.stage_id != "evaluate_hopfield":
            continue
        snapshot = stage.snapshot
        if snapshot.kind != "local":
            continue
        stage_path = Path(stage.resolved_spec.path)
        run_snapshot_root = stage_path.parents[2]
        report = (
            Path(snapshot.workspace)
            / snapshot.store
            / snapshot.commit
            / run_snapshot_root
            / EVALUATION_REPORT_PATH
        )
        if report.exists():
            return report
    return None


def _cloud_report_source(snapshot: GcsStageResultSnapshotRef, path: str) -> str:
    """Render a GCS snapshot member as a readable remote source path."""
    return (
        f"gcs://{snapshot.bucket}/{snapshot.prefix}/{snapshot.owner}/"
        f"{snapshot.workspace}/{snapshot.revision}/{path}"
    )


def _load_pearson_delta_report(
    root: Path, result: RunResult
) -> tuple[dict[str, Any], str] | None:
    """Load the Hopfield PearsonDelta report from local files or cloud snapshots."""
    report_path = _find_pearson_delta_report(root, result)
    if report_path is not None:
        return json.loads(report_path.read_text(encoding="utf-8")), _repo_relative(
            root, report_path
        )

    for stage in result.latest_attempt.resolved_stages:
        if stage.stage_id != "evaluate_hopfield":
            continue
        snapshot = stage.snapshot
        if snapshot.kind != "gcs":
            continue
        stage_path = Path(stage.resolved_spec.path)
        run_snapshot_root = stage_path.parents[2]
        report_path_string = (run_snapshot_root / EVALUATION_REPORT_PATH).as_posix()
        cloud = ViperCloud.for_snapshot(root, snapshot)
        identities = {
            identity.path: identity for identity in cloud.list_files(snapshot)
        }
        identity = identities.get(report_path_string)
        if identity is None:
            continue
        raw = cloud.fetch(cloud.file_ref(snapshot, identity.path))
        if (
            len(raw) != identity.bytes
            or hashlib.sha256(raw).hexdigest() != identity.sha256
        ):
            raise ValueError("remote PearsonDelta report identity changed")
        return json.loads(raw.decode("utf-8")), _cloud_report_source(
            snapshot, identity.path
        )
    return None


def _repo_relative(root: Path, path: Path) -> str:
    """Return one path relative to the repository root when possible."""
    absolute = path if path.is_absolute() else root / path
    try:
        return absolute.relative_to(root).as_posix()
    except ValueError:
        return absolute.as_posix()


def _publish_scoring_truth(
    root: Path, source: GitSource, environment: LocalEnvSpec
) -> tuple[RunArtifactDraft, RunArtifactDraft]:
    """Publish scoring truth once so eval receives a stored benchmark input."""
    scoring_truth_stage = viper_stage(
        publish_scoring_truth,
        stage_id="publish_scoring_truth",
        inputs={
            "scoring_truth": require_canonical_input(
                root,
                "scoring_truth",
                Paths.GLOBAL_CONTROL_SCORING_TRUTH,
                "benchmark",
            )
        },
        outputs=StageOutputs.model_validate(
            {
                "scoring_truth": output(
                    path="inputs/benchmarks/cluster64_hopfield/global_control_scoring_truth.npz",
                    loader=load_path,
                    data_role="benchmark",
                )
            }
        ),
    )
    scoring_truth_experiment = experiment(
        experiment_id="k562_cluster64_hopfield_benchmark_inputs",
        variants=(
            variant(
                "canonical",
                stages=(scoring_truth_stage,),
                estimator=scoring_truth_stage.outputs["scoring_truth"],
            ),
        ),
        replicates=(replicate(seed=123_457),),
    )
    result = execution.run(
        plan(experiment=scoring_truth_experiment, source=source, env=environment),
        repository_root=root,
    )
    if result.status != "succeeded":
        raise RuntimeError(f"benchmark input publication failed: {result.status}")
    artifact = StageArtifactRef(
        stage_id="publish_scoring_truth",
        artifact_name="scoring_truth",
    )
    return (
        run_artifact(
            result.reference,
            artifact,
            path="inputs/benchmarks/cluster64_hopfield/test/global_control_scoring_truth.npz",
            data_role="benchmark",
        ),
        run_artifact(
            result.reference,
            artifact,
            path="inputs/benchmarks/cluster64_hopfield/splits/scoring_truth.npz",
            data_role="benchmark",
        ),
    )


def execute_cluster64_pipeline(  # noqa: C901
    root: Path,
    device_type: str = "mps",
    variant_keys: tuple[str, ...] | None = None,
    experiment_id: str = DEFAULT_EXPERIMENT_ID,
    ctrl19_experiment_id: str | None = None,
    response_bundle_experiment_id: str | None = None,
    response_targets_path: Path | None = None,
    response_targets_metadata_path: Path | None = None,
    coefficient_run: RunSelection | None = None,
    response_base_run: RunSelection | None = None,
    multiplex_run: RunSelection | None = None,
    ctrl19_run: RunSelection | None = None,
    response_bundle_run: RunSelection | None = None,
    rebuild_multiplex_from_source_priors: bool = False,
    gene_catalog_run: RunSelection | None = None,
    protein_domains_run: RunSelection | None = None,
    interaction_family_run: RunSelection | None = None,
    benchmark_id: str = DEFAULT_BENCHMARK_ID,
    benchmark_spec: BenchmarkSpecSelection | None = None,
    threshold: float = 0.0,
) -> dict[str, Any]:
    """Execute Multiplex Graph Diffusion + 192D cluster-prob Hopfield pipeline."""
    _validate_multiplex_rebuild_plan(
        rebuild_multiplex_from_source_priors=rebuild_multiplex_from_source_priors,
        multiplex_run=multiplex_run,
        ctrl19_run=ctrl19_run,
        response_bundle_run=response_bundle_run,
    )
    source = read_source(root)
    compute = (
        CUDAComputeSpec(model="NVIDIA L4", count=1)
        if device_type == "cuda"
        else CPUComputeSpec()
    )
    environment = LocalEnvSpec(
        compute=compute,
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )
    ctrl19_experiment_id = ctrl19_experiment_id or f"{experiment_id}_ctrl19_holdout"
    response_bundle_experiment_id = (
        response_bundle_experiment_id or f"{experiment_id}_response_target_bundle"
    )

    if (response_targets_path is None) != (response_targets_metadata_path is None):
        raise ValueError(
            "response target bundle and metadata overrides must be supplied together"
        )
    response_targets_path = (
        DEFAULT_RESPONSE_TARGETS
        if response_targets_path is None
        else response_targets_path
    )
    response_targets_metadata_path = (
        DEFAULT_RESPONSE_TARGETS_METADATA
        if response_targets_metadata_path is None
        else response_targets_metadata_path
    )
    response_targets = viper_input(
        "response_target_bundle",
        path=str(response_targets_path),
        data_role="training",
    )
    response_targets_metadata = viper_input(
        "response_target_bundle_metadata",
        path=str(response_targets_metadata_path),
        data_role="training",
    )

    print("\n=======================================================")
    print("STEP 1: Extracting fit/tune coefficients from response bundle...")
    print("=======================================================")
    if coefficient_run is None:
        coefficient_experiment = (
            declare_coefficient_targets_from_response_bundle_experiment(
                response_target_bundle=response_targets
            )
        )
        coefficient_result = execution.run(
            plan(experiment=coefficient_experiment, source=source, env=environment),
            repository_root=root,
        )
        if coefficient_result.status != "succeeded":
            raise RuntimeError(
                f"coefficient target extraction failed: {coefficient_result.status}"
            )
        coefficient_target_run_id = coefficient_result.path.parent.name
        _coefficient_target_reference = coefficient_result.reference
        coefficient_target_cloud_ref = _cloud_backed_reference(root, coefficient_result)
    else:
        (
            coefficient_target_run_id,
            _coefficient_target_reference,
            coefficient_target_cloud_ref,
        ) = _reuse_run_reference(root, coefficient_run)
        print(f"Reusing coefficient-target run: {coefficient_target_run_id}")
    print("\n=======================================================")
    print("STEP 2: Extracting unrotated response-target base...")
    print("=======================================================")
    if response_base_run is None:
        response_base_experiment = declare_response_target_base_from_bundle_experiment(
            response_target_bundle=response_targets,
            response_target_bundle_metadata=response_targets_metadata,
        )
        response_base_result = execution.run(
            plan(experiment=response_base_experiment, source=source, env=environment),
            repository_root=root,
        )
        if response_base_result.status != "succeeded":
            raise RuntimeError(
                f"response target base extraction failed: {response_base_result.status}"
            )
        response_base_run_id = response_base_result.path.parent.name
        response_base_reference = response_base_result.reference
        response_base_cloud_ref = _cloud_backed_reference(root, response_base_result)
    else:
        response_base_run_id, response_base_reference, response_base_cloud_ref = (
            _reuse_run_reference(root, response_base_run)
        )
        print(f"Reusing response-base run: {response_base_run_id}")
    response_target_base = run_artifact(
        response_base_reference,
        StageArtifactRef(
            stage_id="extract_response_target_base",
            artifact_name="response_target_base",
        ),
        path="inputs/responses/response_target_base.npz",
        data_role="training",
    )
    response_target_base_metadata = run_artifact(
        response_base_reference,
        StageArtifactRef(
            stage_id="extract_response_target_base",
            artifact_name="response_target_base_metadata",
        ),
        path="inputs/responses/response_target_base.json",
        data_role="training",
    )

    print("\n=======================================================")
    print("STEP 3: Loading stored VIPER Multiplex Graph Diffusion & Family64...")
    print("=======================================================")

    if multiplex_run is None and rebuild_multiplex_from_source_priors:
        multiplex_results = execute_stored_multiplex_family64(
            root,
            response_run=response_base_reference,
            response_stage="extract_response_target_base",
            response_artifact="response_target_base",
            coefficient_run=_coefficient_target_reference,
            coefficient_stage="extract_coefficient_targets",
            coefficient_artifact="coefficient_targets",
            device=_family64_device(device_type),
            gene_catalog_run=gene_catalog_run,
            protein_domains_run=protein_domains_run,
            interaction_family_run=interaction_family_run,
        )
        multiplex_reference = multiplex_results["stored_multiplex_family64"]
        multiplex_run_id = _run_id_from_reference(multiplex_reference)
        multiplex_cloud_ref = _cloud_backed_reference_from_ref(
            root, multiplex_reference
        )
        print(f"Built Multiplex Diffusion & Family64 run: {multiplex_run_id}")
    else:
        multiplex_run = _require_stored_multiplex_run(multiplex_run)
        multiplex_run_id, multiplex_reference, multiplex_cloud_ref = (
            _reuse_run_reference(root, multiplex_run)
        )
        print(f"Reusing Multiplex Diffusion & Family64 run: {multiplex_run_id}")

    print("\n=======================================================")
    print("STEP 4: Publishing benchmark scoring truth...")
    print("=======================================================")
    if benchmark_spec is None:
        benchmark_test, scoring_truth = _publish_scoring_truth(
            root, source, environment
        )
    else:
        benchmark_test, scoring_truth = _reuse_benchmark_inputs(root, benchmark_spec)
        print(f"Reusing benchmark scoring truth from: {benchmark_spec}")

    family64_artifact = run_artifact(
        multiplex_reference,
        StageArtifactRef(stage_id="build_multiplex_family64", artifact_name="prior"),
        path="inputs/hopfield/family64.npz",
        data_role="training",
    )
    print("\n=======================================================")
    print("STEP 5: Rebuilding ctrl19 holdout from coherent family64...")
    print("=======================================================")
    if ctrl19_run is None:
        ctrl19_experiment = declare_ctrl19_holdout_experiment(
            control_state=require_canonical_input(
                root, "control_state", Paths.CONTROL_STATE, "training"
            ),
            perturbation_splits=require_canonical_input(
                root, "perturbation_splits", Paths.PERTURBATION_SPLITS, "training"
            ),
            family64=family64_artifact,
            config=Ctrl19HoldoutConfig(device=device_type),  # type: ignore[arg-type]
            experiment_id=ctrl19_experiment_id,
        )
        ctrl19_result = execution.run(
            plan(experiment=ctrl19_experiment, source=source, env=environment),
            repository_root=root,
        )
        if ctrl19_result.status != "succeeded":
            raise RuntimeError(f"ctrl19 holdout rebuild failed: {ctrl19_result.status}")
        ctrl19_run_id = ctrl19_result.path.parent.name
        ctrl19_reference = ctrl19_result.reference
        ctrl19_cloud_ref = _cloud_backed_reference(root, ctrl19_result)
    else:
        ctrl19_run_id, ctrl19_reference, ctrl19_cloud_ref = _reuse_run_reference(
            root, ctrl19_run
        )
        print(f"Reusing ctrl19 holdout run: {ctrl19_run_id}")
    ctrl19_holdout = run_artifact(
        ctrl19_reference,
        StageArtifactRef(
            stage_id="predict_ctrl19_holdout",
            artifact_name="ctrl19_holdout",
        ),
        path="inputs/control_state/ctrl19_holdout.npz",
        data_role="training",
    )
    ctrl19_holdout_metadata = run_artifact(
        ctrl19_reference,
        StageArtifactRef(
            stage_id="predict_ctrl19_holdout",
            artifact_name="ctrl19_holdout_metadata",
        ),
        path="inputs/control_state/ctrl19_holdout.json",
        data_role="training",
    )

    print("\n=======================================================")
    print("STEP 6: Rebuilding response bundle from fresh ctrl19...")
    print("=======================================================")
    if response_bundle_run is None:
        response_bundle_experiment = declare_response_target_bundle_experiment(
            response_target_base=response_target_base,
            response_target_base_metadata=response_target_base_metadata,
            ctrl19_holdout=ctrl19_holdout,
            ctrl19_holdout_metadata=ctrl19_holdout_metadata,
            experiment_id=response_bundle_experiment_id,
        )
        response_bundle_result = execution.run(
            plan(experiment=response_bundle_experiment, source=source, env=environment),
            repository_root=root,
        )
        if response_bundle_result.status != "succeeded":
            raise RuntimeError(
                "response target bundle rebuild failed: "
                f"{response_bundle_result.status}"
            )
        response_bundle_run_id = response_bundle_result.path.parent.name
        response_bundle_reference = response_bundle_result.reference
        response_bundle_cloud_ref = _cloud_backed_reference(
            root, response_bundle_result
        )
    else:
        response_bundle_run_id, response_bundle_reference, response_bundle_cloud_ref = (
            _reuse_run_reference(root, response_bundle_run)
        )
        print(f"Reusing response-bundle run: {response_bundle_run_id}")
    rebuilt_response_targets = run_artifact(
        response_bundle_reference,
        StageArtifactRef(
            stage_id="build_response_target_bundle",
            artifact_name="response_target_bundle",
        ),
        path="inputs/hopfield/response_target_bundle.npz",
        data_role="training",
    )
    rebuilt_response_targets_metadata = run_artifact(
        response_bundle_reference,
        StageArtifactRef(
            stage_id="build_response_target_bundle",
            artifact_name="response_target_bundle_metadata",
        ),
        path="inputs/hopfield/response_target_bundle.json",
        data_role="training",
    )

    print("\n=======================================================")
    print("STEP 7: Executing 192D Cluster-Prob Hopfield Variants...")
    print("=======================================================")

    hopfield_sources = Cluster64HopfieldSources(
        ctrl19_holdout=ctrl19_holdout,
        family64=family64_artifact,
        gene_catalog=_gene_catalog_input(root, gene_catalog_run),
        ppi_spectral=_ppi_spectral_input(root, interaction_family_run),
        response_targets=rebuilt_response_targets,
        response_targets_metadata=rebuilt_response_targets_metadata,
        scoring_truth=scoring_truth,
        benchmark_test=benchmark_test,
    )

    selected = variant_keys if variant_keys is not None else DEFAULT_VARIANTS
    hopfield_experiment = declare_cluster64_hopfield_experiment(
        hopfield_sources,
        device=device_type,  # type: ignore[arg-type]
        variant_keys=selected,
        experiment_id=experiment_id,
    )
    selected_benchmark = benchmark(
        benchmark_id=benchmark_id,
        eval_id="cluster64_hopfield",
        test=benchmark_test,
        splits={"scoring_truth": scoring_truth},
        metrics=(HOLD_PEARSON_DELTA,),
        criteria=(at_least(HOLD_PEARSON_DELTA, threshold),),
    )

    variant_scores: dict[str, float] = {}
    variant_reports: dict[str, Any] = {}
    hopfield_run_ids: dict[str, str] = {}
    hopfield_cloud_refs: dict[str, dict[str, Any]] = {}

    for var_id in selected:
        print(f"\n--- Running Variant: {var_id} ---")
        hopfield_plan = plan(
            experiment=hopfield_experiment,
            variant=var_id,
            benchmark=selected_benchmark,
            source=source,
            env=environment,
        )
        result = execution.run(hopfield_plan, repository_root=root)
        run_id = result.path.parent.name
        hopfield_run_ids[var_id] = run_id
        hopfield_cloud_refs[var_id] = _cloud_backed_reference(root, result)
        print(f"  Run ID: {run_id}")
        print(f"  Status: {result.status}")

        loaded_report = _load_pearson_delta_report(root, result)
        if loaded_report is not None:
            rep, report_source = loaded_report
            val = rep.get("candidate", {}).get("pearson_delta", float("nan"))
            variant_scores[var_id] = val
            variant_reports[var_id] = rep
            print(f"  Holdout Pearson Delta: {val:.6f}")
            print(f"  PearsonDelta Report: {report_source}")

    print("\n=======================================================")
    print("192D CLUSTER-PROB HOPFIELD VARIANT COMPARISON:")
    print(f"  Multiplex Prior Run ID: {multiplex_run_id}")
    print("-------------------------------------------------------")
    for var_id, score in sorted(variant_scores.items(), key=lambda x: -x[1]):
        run_id_str = hopfield_run_ids.get(var_id, "unknown")
        print(
            f"  * {var_id:<38} (Run {run_id_str[:10]}...): Pearson Delta = {score:.6f}"
        )
    print("=======================================================\n")

    return {
        "coefficient_target_run_id": coefficient_target_run_id,
        "coefficient_target_cloud_ref": coefficient_target_cloud_ref,
        "response_base_run_id": response_base_run_id,
        "response_base_cloud_ref": response_base_cloud_ref,
        "multiplex_run_id": multiplex_run_id,
        "multiplex_cloud_ref": multiplex_cloud_ref,
        "ctrl19_run_id": ctrl19_run_id,
        "ctrl19_cloud_ref": ctrl19_cloud_ref,
        "response_bundle_run_id": response_bundle_run_id,
        "response_bundle_cloud_ref": response_bundle_cloud_ref,
        "hopfield_run_ids": hopfield_run_ids,
        "hopfield_cloud_refs": hopfield_cloud_refs,
        "variant_scores": variant_scores,
        "variant_reports": variant_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute 192D Cluster-Prob Hopfield VIPER Pipeline"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="mps")
    parser.add_argument("--response-targets", type=Path)
    parser.add_argument("--response-targets-metadata", type=Path)
    parser.add_argument("--coefficient-run")
    parser.add_argument("--response-base-run")
    parser.add_argument("--multiplex-run")
    parser.add_argument("--ctrl19-run")
    parser.add_argument("--response-bundle-run")
    parser.add_argument("--rebuild-multiplex-from-source-priors", action="store_true")
    parser.add_argument("--gene-catalog-run")
    parser.add_argument("--protein-domains-run")
    parser.add_argument("--interaction-family-run")
    parser.add_argument("--benchmark-id", default=DEFAULT_BENCHMARK_ID)
    parser.add_argument("--benchmark-spec", type=Path)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument(
        "--experiment-id",
        default=DEFAULT_EXPERIMENT_ID,
        help="Experiment directory to author.",
    )
    parser.add_argument(
        "--ctrl19-experiment-id",
        help=(
            "Experiment directory for the generated ctrl19 holdout. "
            "Default: <experiment-id>_ctrl19_holdout."
        ),
    )
    parser.add_argument(
        "--response-bundle-experiment-id",
        help=(
            "Experiment directory for the generated response-target bundle. "
            "Default: <experiment-id>_response_target_bundle."
        ),
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help=(
            "Subset of variant keys to run. Default is "
            "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600."
        ),
    )
    args = parser.parse_args()

    results = execute_cluster64_pipeline(
        args.root.resolve(),
        device_type=args.device,
        variant_keys=tuple(args.variants) if args.variants else None,
        experiment_id=args.experiment_id,
        ctrl19_experiment_id=args.ctrl19_experiment_id,
        response_bundle_experiment_id=args.response_bundle_experiment_id,
        response_targets_path=args.response_targets,
        response_targets_metadata_path=args.response_targets_metadata,
        coefficient_run=args.coefficient_run,
        response_base_run=args.response_base_run,
        multiplex_run=args.multiplex_run,
        ctrl19_run=args.ctrl19_run,
        response_bundle_run=args.response_bundle_run,
        rebuild_multiplex_from_source_priors=(
            args.rebuild_multiplex_from_source_priors
        ),
        gene_catalog_run=args.gene_catalog_run,
        protein_domains_run=args.protein_domains_run,
        interaction_family_run=args.interaction_family_run,
        benchmark_id=args.benchmark_id,
        benchmark_spec=args.benchmark_spec,
        threshold=args.threshold,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
