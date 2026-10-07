# Reproducing the gap decomposition

Model execution is restricted by both workflow labels and a hostname/CUDA gate to GitHub Actions on mantra-rico-l4-regular-2. Repository branch: experiment/direct-mil-gap-20260926. The local terminal only edits source, dispatches Actions, retrieves reports, and aggregates already-scored results.

## Immutable starting point

CURRENT uses the original config archive/configs/frozen_direct_mil_unified_encoder_candidate_2026-09-25.json, source 95187fabb09db342ab848f5c9c77c2a9c8eb4f2a and canonical checkpoint SHA256 3a64a2580ed159a0297767a509cf985fa16bfc54c81d4feeda42cbf8e2afb8e1. Its cloud revision is 42d50112b7887b1e94166b16691a3846295918b74cfc802644f0cfd13bcc5b69.

Each numerical panel gates itself on the exact original three-seed replay. It stops before interventions if the canonical score differs by more than 1e-9 or saved arrays differ by more than 1e-6. Observed replay error was 0.0.

A 45-file replay-input capsule, including original checkpoints, original prediction arrays, current frozen inputs, original manifest and recovered historical inputs, is hash-pinned in archive/configs/direct_mil_gap_replay_inputs.json. Capsule run: 36274390973. ViperCloud revision: c615a2a70daff91eedfe199095b414fc4251c9bfba31df937c2ae90f006a22e3. All 56 cloud files were verified.

## Restore and dispatch

Use the existing runner's authenticated ViperCloud environment. These commands belong in an Actions job using the same L4 label and environment as the included workflows:

```sh
/home/machina/rico/.venv/bin/python tools/direct_mil_gap_restore.py --receipt archive/configs/direct_mil_gap_replay_inputs.json
/home/machina/rico/.venv/bin/python tools/direct_mil_gap_restore.py --receipt archive/reports/direct_mil_gap/ARTIFACT_REGISTRY.json
```

The restorer checks hashes and refuses to overwrite differing bytes. Its destinations are restricted to the experiment directory. To restore only one completed result snapshot, add --only-run followed by its Actions run ID. ARTIFACT_REGISTRY.json records 1,414 published result files, including checkpoints, coefficients, identities, gene predictions and code receipts. These are independently published, coherent Viper snapshots; no nested execute_family64_foundation run is needed.

The teacher-method and seven-block tests additionally use archive/configs/direct_mil_gap_materialized_inputs.json. tools/direct_mil_gap_stage.py restores these already-materialized, hash-pinned GCS sources. Teacher residual observation labels contain FIT and TUNE only; HOLD cells are rejected.

Dispatch an existing workflow with GitHub CLI, for example:

```sh
gh workflow run direct-mil-gap-final-seeds.yml --ref experiment/direct-mil-gap-20260926
gh workflow run direct-mil-gap-interactions.yml --ref experiment/direct-mil-gap-20260926
```

The dispatch does the experiment on the runner. Do not run the model modules on the local terminal. Each result records its executed commit; check out that commit to reproduce an earlier arm exactly. New workflow names may need a push registration before GitHub accepts workflow_dispatch on a non-default branch.

## Harness and fixed policy

The modules under src/rico/experiments/direct_mil_gap*.py expose the M(S) harness. The learning module accepts --specs with a JSON list. Each spec declares the changed components, fixed settings and whether archived upstreams make it a historical diagnostic. Teacher keys, coefficient target, training memory, inference memory, student descriptor, separate family similarity, training scorer and inference scorer are independent switches.

Scorer-only and memory-only arms reuse the frozen student. Inference interactions reuse completed checkpoints by path and hash. Readout arms use saved coefficients. Student learning is rerun only when its inputs or objective change.

All settings are fixed before the arm's HOLD evaluation. Checkpoints use greatest TUNE Pearson delta, earliest tie, over the declared curve. The fixed historical epoch-96 restoration is a predeclared diagnostic endpoint, not a HOLD-selected checkpoint. The historical TUNE coefficient-correlation selection policy is reported separately.

The first screen is followed by the predeclared interaction/restoration config. Later target and numerical-runtime tests follow specific metadata contradictions and byte mismatches; their protocols and commits precede their HOLD results. No cumulative order is chosen by greedy HOLD improvement.

## Exact archives versus method ports

The selected historical descriptor is the exact 144+32 artifact, with zero-error archived query replay. It is different from the requested seven-block 64+112 builder. That seven-block method was implemented over pinned current source arrays and current FIT coefficient targets, using the real grouped-ridge/regulatory/physical-PPI paths. The rejected PPR-sink/ripple approximation was never used.

The archived FIT-only completion file removes TUNE response supervision from completion, but still depends on a response basis fitted on FIT+TUNE. It is not a fully strict descriptor. Fully rebuilding the selected five-block 144-D biological representation and the teacher's original 123-D conditioning against current FIT-only data remains an upstream-equivalence limitation. The strict method ports must not be described as byte-identical replacements.

The archived 210-D inference donor values and the archived 210-D training targets are different artifacts. The recovered training-target SHA256 is 387b195778ce7c5a5b33024b3a841fdb9a294bc44ff35ab19d32d8b07da1e5fd; its contract ridge-encodes ctrl19-matched response into the active decoder. Only FIT and TUNE targets were loaded.

The historical native readout uses 210 coefficients, 16 routes, 19 controls and an intercept, ridge 1400, shrink 0.58, slope ridge 10 and clipping [0.75,1.35]. The adapted 2×2 uses current global-control FIT truth/current shift, with a fixed decoder projection for current-coefficient routes. The native parity test separately restores historical FIT truth and native shift routing.

## Numerical runtime and residual

The current verified runtime is Python 3.13.15, NumPy 2.5.3, PyTorch 2.14.0+cu130, CUDA 13.0. The archived report lists NumPy 1.26.4, PyTorch 2.10.0+cu129, CUDA 12.9.

The isolated numerical A/B uses a separate environment under the experiment directory. Python 3.11 is required for the supported NumPy 1.26.4 wheel; this compatibility difference is explicit. The original current environment is not changed.

A dependency-minimal training worker matches every parameter of the current-runtime 96-epoch reconstruction with error 0.0. Old-NumPy memory is then substituted alone, followed by the old PyTorch/CUDA runtime with memory held fixed. Each runtime verifies its saved predictions in a fresh process before HOLD evaluation.

Old NumPy produced the same memory hash and scores. Old PyTorch/CUDA adds 0.000849818 HOLD at the fixed epoch96 endpoint. The resulting 0.583428248 Step02 score still trails the archived-state/common-current-readout score 0.583753956 by 0.000325708. This is an unresolved archived-state residual, 1.17% of the nominal gap. The original transformed-memory array fingerprint is not matched; it must not be called exact training reconstruction. Archived selected-state inference and native calibration do replay.

## Legality and uncertainty

All new FIT model/readout fits use FIT rows; TUNE selects only; no new FIT+TUNE refit occurs. Archived upstream basis, completion and shift violations are labeled in each diagnostic arm. The control_archived_shift row retains FIT_plus_TUNE_refit=true for its archived upstream shift model; no new refit was performed. The original archived training report contains HOLD monitoring, although its selection metric is TUNE coefficient correlation; it is excluded from strict promotion.

The separate strict candidate config is archive/configs/frozen_direct_mil_gap_candidate_2026-09-26.json. Its current-runtime result snapshot is e1846b9f098d01aa3e3f8f9a92bf51d862ea7ac3c70be06c76cc37c62eb8a6f8, run 36272666552, executed source 1ac0cb10d965db60dca7ef0a72babde4a36c016a. Canonical checkpoint hash: c3a667d00e9cedbba522646c113d6eb7fbff3c181447859ad63d2e9c5b8e2ee5. All 30 cloud files and all fresh-process predictions were verified.

Its mean paired HOLD improvement is +0.000079246. The descriptive crossed seed/perturbation bootstrap interval is [-0.000654686,+0.000795892]. Only three student seeds and one fixed teacher/split were used; model-selection uncertainty is not included, and repeatedly observed HOLD is not a new independent test. The original frozen CURRENT remains unchanged; no production merge or replacement was performed.

Historical source excerpts and original build metadata are preserved in source_evidence/ with hashes. ALL_ARMS.json retains every completed arm/checkpoint, including negative and nonselected outcomes. Generate the Markdown table from these saved reports with tools/direct_mil_gap_report.py; that aggregation does not execute an experiment.

