# Verified GitHub artifact cleanup — 2026-09-27

Repository: `pvd232/rico-rebuild`. User authorized removing older Actions output to restore storage headroom while preserving the pipeline.

Archived and deleted 59 artifact ZIPs (13,422,051,863 bytes; 12.50026 GiB). The post-deletion repository inventory contains 221 artifacts totaling 62,020,217 bytes (59.15 MiB). These are current stored-byte counts, not an estimate of accrued billing charges.

No workflow runs, logs, workflow definitions, branches, releases, caches, model files, source data or Viper archives were deleted. Small and newer GitHub artifacts were preserved.

## Recovery

Every removed ZIP is stored byte-for-byte in Viper Cloud snapshot:
`ced5be32f8ec99cfb18b36a1f56237446ea485b9cd485c0e08e4bcb0398ee695`

Destination: bucket `mantra-mlfg-prod-uscentral1-8e7a`, Viper prefix `viper`, owner `pvd232`, workspace `rico_rebuild`.

Snapshot paths are `maintenance/github_artifact_archive/20260927/<artifact_id>.zip`. The original name, workflow run, SHA256 and byte size are in `archived_artifacts.json`; `archive_cloud.ref.json` is the verified snapshot manifest. Deleting a GitHub artifact does not restore its former download link; retrieve the retained ZIP from Viper instead.

## Safety gates and audit

Selection was limited to nonexpired artifacts larger than 10 MiB created before 2026-09-27 12:00 UTC. Each originating run had to be completed. Each full downloaded ZIP was checked against GitHub's own SHA256 digest and byte size before Viper publication. All 63 archive objects were verified before any deletion.

The deletion program rechecked current artifact identity, name, digest, size and completed-run status. All 59 DELETE requests returned HTTP 204. A fresh paginated inventory confirmed all deleted IDs were absent. See `deletion_plan.json`, `deletion_results.json`, `inventory_before.json`, `inventory_after.json` and `summary.json`.

The archive and deletion scripts are retained for reproducibility; neither changes workflow configuration or account billing settings. GitHub documents that storage accounting can take 6–12 hours to refresh, so a separate tiny artifact-upload probe tests actual availability rather than assuming the quota has refreshed.

## Actual pipeline test

Post-cleanup Actions run `36345943162` completed successfully on `mantra-rico-l4`, replayed all 12 frozen prediction matrices and published the freeze evidence to Viper. Its optional GitHub artifact probe still encountered the quota error, and the run artifact API returned zero artifacts. The step's continue-on-error conclusion is not evidence of a successful upload. `pipeline_check.json` records this distinction. GitHub duplicate uploads remain subject to accounting refresh; the tested execution and primary Viper-output pipeline work now.
