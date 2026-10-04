# MIL publication cleanup review

Reviewed after the first implementation pass against the active recipe and
[PR #5](https://github.com/pvd232/rico-rebuild/pull/5).

## Scope

187 clearly superseded source/tool files moved to neighboring `archive/`
directories. `ARCHIVE_MAP.json` is the complete one-to-one mapping. Executable
imports and workflow references follow the moves. Active shared graph, identity,
prior, and Hopfield code remains available under its established paths.

Inference and optimizer setup are extracted from model construction. Canonical
proxy refresh is separate from archived biological encoders. Historical branches
load only when explicitly selected. Existing helper import names are re-exported;
no checkpoint keys, architecture fields, stage names, or equations are changed.

## Viper review

- `pearson_delta` remains a registered stateless metric that calls the canonical
  torch implementation for both live arrays and prediction artifacts. TUNE/HOLD
  are split configuration, not separate metric identities.
- `shared_program_objective` is a registered stateless metric. It recomputes the
  five weighted terms from complete tensor-level inputs and rejects precomputed
  scalar components. Training uses the same `compute_objective` definition.
- Detached measurement occurs before optimizer updates. Tests verify exact
  float32/float64 values and gradients, response to every loss path, isolated
  tensor-mapping measurement, and no RNG/input/gradient mutation.
- The Viper adapter owns declared I/O, configs, metric recording, and resume
  serialization. The publisher owns the plan, runtime, benchmark and uploads.
  Model code neither imports experiment drivers nor patches their functions.
- Prepared inputs use their explicit tensor-schema constructor; the current
  path does not call the older shared graph's `from_episode` migration factory.
  Parameters are registered through normal module construction. Data-only
  checkpoint loading uses `weights_only=True` and strict state-dict replay.
- A fresh process imports the current model, training, input loader, inference,
  optimization and Viper stage without loading any `rico.*.archive.*` module.

## Validation and issues resolved

- 117 relevant tests passed; 2 existing CUDA-only tests skipped on the Mac.
- All 20 before/after CPU construction-state and prediction records match
  exactly, including the affine-context configuration, reload, and alternate
  process/context settings in the existing constructor fixture.
- 72 domain function/class definitions retain identical numerical ASTs after
  removing import statements; no newly unresolved internal imports.
- Source/tools compile and `git diff --check` passes.
- Initial failures were test-environment issues: an older globally installed
  Viper, missing sparse-checkout source catalog, and a subprocess inheriting
  an unrelated installed RICO. Resolved with an isolated environment using the
  repository-pinned Viper, the exact tracked catalog, and explicit test
  subprocess source path. No numerical or metric workaround was introduced.

Evidence: `reports/publication_cleanup/review.json`, `cpu_parity.json`, and
`tests.xml`. Prior Viper receipts and historical source-hash guards are unchanged;
exact historical replay uses the commit recorded in those receipts.

## Remaining limit

This is a reviewed source-layout change, not a newly Viper-verified GPU run.
L4 access is blocked by expired Google IAP credentials. The previously verified
HOLD score remains evidence for the preceding experiment; CPU exact replay and
unchanged numerical definitions support this cleanup, without claiming a fresh
GPU benchmark. No merge or release tag is created by this change.
