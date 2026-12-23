# Historical STRING112 MIL benchmark

**Viper independently confirmed MIL with all-treated OT, aligned control
Family64 and STRING112**, seed **123464**. Candidate and confirmation have
identical model-artifact and HOLD-prediction digests and identical HOLD scores.
The independent confirmation reran the complete six-stage model pipeline,
including training. [G](G_RELEASE.md) supersedes this release for prediction. The
[earlier direct checkpoint](../models/archive/direct_mil_string112_direct_20261006.json)
is retained as a historical comparison.

| Execution | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|
| Original direct run | 0.662892055555348 | 0.6245666905880851 |
| Native Viper candidate | 0.6628920542935494 | 0.6245667841450133 |
| Independent confirmation | — | 0.6245667841450133 |

TUNE selected pass **6**; training completed **7** passes. HOLD has informed
model development, so these remain development results.

## Records

- [Benchmark declaration](../benchmarks/mil_string112_certification_20261006.spec.yaml).
- [Official benchmark result](../experiments/mil_string112_certification_20261006/runs/mil_string112_certification_20261006/01M49ZW4M1H2RX8QM447KP45C7/benchmark.result.yaml): artifact digests, metric values and `status: verified`.
- [Verification summary](../experiments/mil_string112_certification_20261006/verification.json).
- [Training comparison](../experiments/mil_string112_certification_20261006/training_comparison.json).
- [October checkpoint download catalogue](../configs/inputs/mil_frozen_bundle.json): the same eight inputs, associated with the selected native checkpoint.
- [Prepared-input download catalogue](../experiments/mil_string112_certification_20261006/bundle.json): eight files with SHA-256 hashes, byte counts and authenticated download locations.
- [Input acquisition](../experiments/mil_string112_certification_20261006/acquisition.json).
- [October model pointer](../models/archive/direct_mil_string112_20261007.json): the selected checkpoint and its verification status.

## What the confirmation establishes

The native benchmark checks the prepared-input downloads, model stages, training,
HOLD inference, metric recomputation and exact candidate–confirmation agreement.
Original-source reconstruction records remain linked from the input catalogue;
this benchmark did not repeat or newly certify that reconstruction.

Native training produced a different checkpoint from the earlier direct run.
Evaluation targets are identical; maximum prediction differences are
**3.89 × 10⁻⁵** on TUNE and **6.63 × 10⁻⁵** on HOLD. Exact reproduction of the
original checkpoint has therefore **not** been established. The native HOLD
score differs by **9.36 × 10⁻⁸**. Its exact agreement with an independent native
execution applies to the native checkpoint:
`ecab7488f695bd74ae92784d69c1a0f612711d748cf1912e92d28a0a21c886ba`.

Replaying the response projection and control predictor introduced float32
rounding differences within PyTorch's default float32 tolerance. Those stages
check the recomputed values and emit the exact saved input tensors. The model
and prediction comparisons in the independent benchmark remain exact.

## Recovery and environment

The remote environment initially contained an older Viper checkout despite the
repository's declared dependency. Installing the declared commit
`a6bc9452a04796fa17397896903bdc13e8afd8bb` repaired resume-state validation.
The completed candidate was recovered by reusing all six numerical stages;
**no stages were rerun for that repair**. Independent confirmation then executed
a fresh six-stage pipeline. The [recovery record](../experiments/mil_string112_certification_20261006/training_candidate.json)
and both attempts remain available.

Hopfield was not retrained or newly confirmed by this benchmark.

## Storage

The eight prepared inputs are available through the authenticated download
locations in the catalogue. Selected native checkpoint and prediction files have
local copies under the producing run. The
[cloud snapshot archive](../experiments/mil_string112_certification_20261006/snapshot_archive.json)
preserves every immutable local snapshot, including both executions and their
original reference identities. Its stored SHA-256 and byte count were checked
through ViperCloud. Restoring the archive at the recorded workspace path makes
the original local references resolvable.

The [promoted cloud run](../experiments/mil_string112_certification_20261006/cloud_run_reference.json)
has a cloud-backed reference graph verified by Viper after publication.
[Publication references](../experiments/mil_string112_certification_20261006/publication.json)
identify the native checkpoint, predictions and byte-preserved benchmark result.
The original benchmark result retains local snapshot references; the snapshot
archive preserves their exact contents. Cloud promotion executed no model stages.
