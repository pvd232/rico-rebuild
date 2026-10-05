"""Publish a confirmed run and retain its exact cloud checkpoint reference."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

from viper._cloud import PublicationSource, ViperCloudDestination, manifest_revision
from viper._source import RunFetcher
from viper._verification.storage import read_resolved_file
from viper.artifacts import ResolvedSingleFileArtifact
from viper.benchmark import BenchmarkResult
from viper.cloud import ViperCloud
from viper.evidence import VerificationPolicy
from viper.execution._promotion import _RunGraphPromoter
from viper.gcs import GcsProvider
from viper.references import (
    GcsStageResultSnapshotRef,
    ResolvedBenchmarkResultRef,
    SnapshotFileRef,
    resolve_snapshot_file_ref,
)
from viper.runs import ResolvedRun, RunAttempt
from viper.serialization import parse_yaml_bytes
from viper.stages import ResolvedTrainSpec
from viper.storage import LocalArtifactStore, load_storage_settings
from viper.verification import verify_benchmark_result

from rico.repository import git_source_environment, read_git_source


class SealedCloud(ViperCloud):
    """Reuse an already sealed identical snapshot before full cloud verification."""

    def publish(
        self,
        destination: ViperCloudDestination,
        sources: Mapping[str, PublicationSource],
    ) -> tuple[GcsStageResultSnapshotRef, tuple[SnapshotFileRef, ...]]:
        provider = self.provider
        if not isinstance(provider, GcsProvider):
            raise TypeError("This deployment requires GCS")
        files = tuple(
            _RunGraphPromoter.source_identity(path, source)
            for path, source in sorted(sources.items())
        )
        revision = manifest_revision(files)
        snapshot = GcsStageResultSnapshotRef(
            bucket=provider.bucket_name,
            prefix=provider.prefix,
            owner=destination.owner,
            workspace=destination.workspace,
            revision=revision,
        )
        manifest_key = provider._manifest_key(
            destination.owner, destination.workspace, revision
        )
        if provider.bucket.blob(manifest_key).exists(
            timeout=provider.operation_timeout
        ):
            if self.list_files(snapshot) != files:
                raise ValueError(
                    "Existing sealed snapshot differs from verified local bytes"
                )
            return snapshot, files
        promoted, selected = super().publish(destination, sources)
        if not isinstance(promoted, GcsStageResultSnapshotRef):
            raise TypeError("Expected GCS snapshot")
        return promoted, selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    run = args.run.resolve()
    benchmark_path = run / "benchmark.result.yaml"
    benchmark_raw = benchmark_path.read_bytes()
    benchmark = BenchmarkResult.model_validate(parse_yaml_bytes(benchmark_raw))
    if benchmark.status != "verified":
        raise ValueError("Publication requires a verified independent benchmark")
    destination = run / "cloud_run.ref.json"
    source = read_git_source(root)
    store = LocalArtifactStore(root)
    fetcher = RunFetcher(root, store, str(source.repository))
    with git_source_environment(source):
        settings = load_storage_settings(root)
        if settings.repository is None:
            raise ValueError("Cloud repository must be configured")
        local_reference = ResolvedBenchmarkResultRef.model_validate(
            store.resolved_files(
                {benchmark_path.relative_to(root).as_posix(): benchmark_raw}
            )[0].model_dump()
        )
        promoter = _RunGraphPromoter(
            root,
            SealedCloud(root, settings.repository),
            ViperCloudDestination(owner="pvd232", workspace="rico_rebuild"),
        )
        promoter.discover_reference(local_reference, BenchmarkResult.model_validate)
        cloud_reference = ResolvedBenchmarkResultRef.model_validate(
            promoter.promote_reference(local_reference).model_dump()
        )
        (run / "pending_cloud_benchmark.ref.json").write_text(
            cloud_reference.model_dump_json(indent=2) + "\n"
        )
        cloud_raw = read_resolved_file(cloud_reference, fetcher=fetcher)
        cloud_result = BenchmarkResult.model_validate(parse_yaml_bytes(cloud_raw))
        verify_benchmark_result(
            cloud_result,
            policy=VerificationPolicy(
                trusted_source_repositories=frozenset({str(source.repository)})
            ),
            fetcher=fetcher,
        )
        (run / "benchmark.result.cloud.yaml").write_bytes(cloud_raw)
        (run / "cloud_benchmark.ref.json").write_text(
            cloud_reference.model_dump_json(indent=2) + "\n"
        )
        reference = cloud_result.run
        destination.write_text(reference.model_dump_json(indent=2) + "\n")
        record = ResolvedRun.model_validate(
            parse_yaml_bytes(read_resolved_file(reference, fetcher=fetcher))
        )
        selected = None
        for attempt_ref in record.attempts:
            attempt = RunAttempt.model_validate(
                parse_yaml_bytes(read_resolved_file(attempt_ref, fetcher=fetcher))
            )
            if attempt.attempt_id == record.successful_attempt_id:
                selected = attempt
                break
        if selected is None:
            raise ValueError("Successful attempt unavailable")
        for stage_ref in selected.resolved_stages:
            if stage_ref.stage_id not in ("train_hopfield", "train_shared_program"):
                continue
            stage = ResolvedTrainSpec.model_validate(
                parse_yaml_bytes(
                    read_resolved_file(
                        resolve_snapshot_file_ref(
                            stage_ref.snapshot, stage_ref.resolved_spec
                        ),
                        fetcher=fetcher,
                    )
                )
            )
            model = stage.artifacts["model"]
            if not isinstance(model, ResolvedSingleFileArtifact):
                raise ValueError("Checkpoint must be a single file")
            checkpoint = resolve_snapshot_file_ref(stage_ref.snapshot, model.file)
            (run / "cloud_checkpoint.ref.json").write_text(
                checkpoint.model_dump_json(indent=2) + "\n"
            )
            print(destination, checkpoint.model_dump_json(), flush=True)
            return
        raise ValueError("Trained model unavailable")


if __name__ == "__main__":
    main()
