# Stage 1: spectral-G/GenePT on the fully aligned base

**Decision: retain the aligned baseline.** Neither graph addition improves the
canonical HOLD endpoint with the original teacher, scorer and16-epoch training
recipe held fixed. No serving pointer or base receipt was changed. These are
one-student-seed results; no multi-seed negative claim is made.

Executed [run36536836028](https://github.com/pvd232/rico-rebuild/actions/runs/36536836028)
on `mantra-rico-l4`, source commit `b5fc3c04c1c20f090083ac5c68c36b9c82bc5c2a`.
The [protocol](STAGE1_PROTOCOL.md) was committed before the run. Baseline:
[`frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json`](../../../archive/configs/frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json).

## Matched canonical results

Teacher seed123460 is fixed and frozen. Every row trains student123460 for16
epochs with the same batch order, unchanged176D biological identity, scorer
T0.2/family4, objective, LR0.001 and biological-head LR0.003. All parameters
fit FIT only. HOLD is a development endpoint, not an independent test.

| Arm | TUNE PD | HOLD PD | HOLD change versus baseline |
|---|---:|---:|---:|
| Baseline, freshly reproduced | 0.366347762 | 0.589589618 | +0.000000000 |
| Baseline + spectral-G | 0.365509776 | 0.587441017 | -0.002148601 |
| Baseline + spectral-G + GenePT | 0.364820064 | 0.588619834 | -0.000969783 |

GenePT contributes **+0.001178817 HOLD relative to graph alone**, while the
combined arm remains below the unchanged baseline. Both new arms failed the
predeclared positive-canonical-HOLD gate. Consequently the two additional
student seeds were not run. The three-student baseline mean remains0.589048610.

## What the diagnostics establish

| Arm | FIT coefficient MSE | FIT student/teacher cosine | TUNE coefficient correlation |
|---|---:|---:|---:|
| Baseline | 0.017392684 | 0.827351 | 0.617841 |
| Graph | 0.017289313 | 0.835077 | 0.616843 |
| Graph + GenePT | 0.017214295 | 0.838514 | 0.614966 |

The graph learned and improved FIT reconstruction and alignment. TUNE
coefficient correlation and gene-space PD nevertheless declined. This is a
generalization/objective-transfer warning, not evidence that gradients failed
or that the student could not align with this teacher. It does not identify
the cause uniquely or rule out benefit after changing teacher/scorer training.

In the GenePT arm, the added input weight norm is4.1311, message-map change
norm3.1330, alpha0.3565 and text-projection norm1.7359. New parameters had
nonzero gradients after the zero-initialized input gate began learning.

## Verification

- All three saved baseline students replay exactly. Fresh canonical baseline
  training reproduces the pinned state tensor-for-tensor and all predictions.
- Appending a zero graph contribution reproduces both fresh and trained
  baseline predictions exactly, without changing the176-wide affine operation.
- The graph response operator reproduces the original implementation exactly.
- Every FIT query's direct response is excluded at all21 graph positions and
  from KNN fallback donors. Exact eligible top16 values and a query-response
  mutation check passed. Shared transforms remain FIT-fitted, not cross-fitted.
- Changing text at observed graph nodes has no effect. Teacher, identity,
  coefficient, decoder, control-shift and normalization hashes remain unchanged.
- All three new checkpoints/predictions replay in a fresh process with maximum
  absolute error0.0. Numerical artifacts remain in the verified Viper snapshot
  referenced by the [cloud receipt](../../../archive/reports/direct_mil_integration_staged/runs/36536836028/cloud_results.ref.json).

## Next stage

Keep graph additions off in the active experimental base. Begin the separate
teacher branch with Control64 conditioning while preserving the full176D
biological pathway, followed by separately measured FiLM and response anchoring.
Revisit graph+GenePT in a matched interaction test after a supported teacher
change. Do not count the historical graph lift as transferred by this sprint.

Raw [results](../../../archive/reports/direct_mil_integration_staged/runs/36536836028/results.json),
[parity and gradient checks](../../../archive/reports/direct_mil_integration_staged/runs/36536836028/preflight.json),
[graph manifest](../../../archive/reports/direct_mil_integration_staged/runs/36536836028/graph_manifest.json), and
[fresh-process verification](../../../archive/reports/direct_mil_integration_staged/runs/36536836028/runner_verification.json)
preserve every completed arm, including the negative outcomes.
