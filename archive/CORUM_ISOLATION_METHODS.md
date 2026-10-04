# Incremental Family64 source removal

The initial experiment removes the frozen CORUM contribution only from the
student query input and the biological part of query/donor retrieval similarity.
The teacher's complete Family64, Family64-based response graph donor proxies,
CORUM process memberships, Interaction112, control probabilities, control shifts,
response basis, and existing training recipe remain in use.

CORUM already enters the mechanism/process graph as complex memberships. This
experiment asks whether those existing paths and other retained information can
support prediction after removing its direct student identity contribution. It
does not remove CORUM from the model, identify its total causal contribution, or
establish that a particular retained route compensates for removal.

## Frozen decomposition

Reconstruct the original FIT-standardized gene-family, CORUM, and GO257 blocks.
Keep the joint ridge kernel, FIT response target coordinates, and full-source
output standard deviations fixed. Recover source-specific primal coefficients
using the same Cholesky factor and targets; evaluate contributions in float64,
center on FIT, and divide by the original output standard deviations. The
original full float32 solve must reproduce prepared Family64 within 5e-5.
Partitioning the solve changes summation order: bound component-sum error at
5e-4 maximum and 5e-5 RMS on the unit-FIT-variance scale, record it, and retain
the original roundoff residual in the student tensor. Subtract only the CORUM
contribution. No source-specific refit or output rescaling is performed.
Correlations among sources remain; this is conditional source removal.

The student's original Family64 training-noise standard deviations are retained.
Teacher and graph inputs are read from the unchanged original `family` tensor;
only student feature assembly reads the separate `student_family` tensor.
Saved checkpoints carry both tensors and the intervention receipt.

## Short first comparison

Fresh matched seed 123464, selected affine architecture, no minimum passes,
TUNE patience 3 and meaningful gain above 0.0001; 32 passes is only a ceiling.
HOLD PD is measured at the TUNE-selected checkpoint and is diagnostic only.
The previous independently verified F64_prepared seed123464 result supplies the
reference. The default source path retains the exact original computation;
the new override applies only when the declared dependency includes it. Reuse
the completed baseline to avoid duplicate training. The one new removal fit
uses GPU-resident tensors, unchanged precision, and declared-input VIPER stages.
GitHub Actions owns the full-data CUDA gate and training controller on the
self-hosted L4. Pass logs stream live; the workflow retains small evidence
artifacts, while VIPER preserves model/training artifacts in ViperCloud.

CUDA checks require identical teacher inputs, graph seeds, control shifts,
Interaction112, and noise scale; changed student features; finite full-data
gradients; and exact checkpoint reload predictions. Report input hashes and
source hashes, preserve artifacts in ViperCloud before any local eviction.

After this diagnostic, any graph transfer is a separate explicit experiment.
Reuse authenticated complex IDs/memberships. Compare removal versus delivery
through response-graph annotation messages, keeping process inputs fixed; then
an addition control and matched shuffled memberships if justified. Advance to
graph-proxy and teacher removal separately. Control replacement stays outside
this study. Prepared GO257 and raw GO memberships have different representations
and require their own archive/provenance/coverage comparison before migration.

## Matched second seed

Seed123464 completed nine passes, selected pass6, TUNE0.664603656 and diagnostic
HOLD0.621092629. Changes versus the matched prepared reference are +0.000523009
and +0.000344585. Paired perturbation bootstrap intervals cross zero:
TUNE [-0.000479256,+0.002198353], HOLD [-0.000274395,+0.001225872]. Teacher
initialization and all teacher epoch losses match exactly. The modest positive
TUNE effect triggers one matched seed123461 removal fit before further migration.
Reuse the completed S7_combined_s123461 reference (no minimum, patience3), verify
all four prepared-input hashes and common teacher training history, and retain
the same source decomposition and numerical implementation. This is a second
training seed, distinct from native VIPER same-seed independent confirmation.
Do not attribute preserved performance to any single remaining biological path.
