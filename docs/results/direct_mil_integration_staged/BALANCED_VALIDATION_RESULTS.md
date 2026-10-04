# Balanced304 continuation and student-seed validation

Retain the user-frozen16-epoch canonical model. Its exact continuation to32
lost TUNE and was effectively flat on HOLD. The two additional student seeds
support similar performance with this teacher, but do not reach the0.595 target.
No frozen baseline or go-forward pointer was overwritten.

| Student seed | Epoch | TUNE PD | HOLD PD | Learned Family/interaction amplitude ratio |
|---|---:|---:|---:|---:|
|123460|16|0.366626606|0.590142128|8.0715|
|123460|32|0.365917462|0.590119158|9.2884|
|123461|16|0.366669595|0.592369694|8.2495|
|123462|16|0.365774742|0.590729629|8.2771|

TUNE selected16 before the additional seed fits and new HOLD scoring. No
best-seed selection or ensemble was performed. At16, the three-student mean is
TUNE0.366356981 (sample SD0.000504692), HOLD0.591080484 (sample SD0.001154486).
All three share the frozen teacher123460/25, so these are conditional student
replications, not independent full-pipeline replications.

The32 continuation changes canonical TUNE by-0.000709145 and HOLD by-0.000022970.
Increasing the learned ratio further did not improve either endpoint. This
does not prove global convergence or an optimal biological weighting.

## Gradient and error diagnostics

All three16-epoch ratios fall between8.07 and8.28. On the common fixed FIT probe,
response-input gradient RMS is3.21e-5 to3.29e-5, Family1.09e-5 to1.15e-5,
interaction2.30e-7 to2.42e-7. Interaction gradients remain nonzero. At32, the
interaction gradient falls to1.75e-7 as the ratio increases to9.29.

No step clipped. Maximum joint preclip gradient norms were0.641,0.611 and0.628
for the canonical/123461/123462 trajectories, versus threshold5. Complete
parameter-relative and per-loss gradients, optimizer updates, matrix/block
norms, conditioning, Gram/retrieval alignment and donor sensitivity are in each
arm's diagnostics/history JSON. All per-perturbation and magnitude/HGNC/Family64
neighborhood profiles, including regressions, are in the error-profile archive.

Against canonical C16, seed123461 improves147/273 perturbations and worsens126;
seed123462 improves141 and worsens132. Their five largest gains contribute
0.002303 and0.002786 to aggregate PD respectively, versus total gains0.002228
and0.000588. Seed differences remain heterogeneous; a stronger mean is not a
uniform family-level improvement. These descriptive comparisons change the
student seed and are not matched treatment effects.

## Exact continuation and provenance

Run [36554612243](https://github.com/pvd232/rico-rebuild/actions/runs/36554612243),
source `e76951059f9e55cc659200adf931090e3eec6115`, on mantra-rico-l4.
[Protocol](BALANCED_VALIDATION_PROTOCOL.md).

The original checkpoint stores model and Adam state, but not RNG state. The
continuation regenerates all192 prior minibatch/withholding episodes and checks
them against archived tensors. Baseline predictions and gradient diagnostics
replay exactly. The model has no dropout, and the actual forward/backward/update
step consumes no global RNG. The regenerated explicit generators therefore
provide the exact next batch/mask states. Adam is restored without reset.
New checkpoints include generator and global RNG states for future resumption.

A separate process reloaded and replayed all four checkpoints with maximum
prediction error0, verified optimizer state restoration and input immutability.
Viper snapshot `6eb0ed4f009c7e1ab32a9bd09014dad0f58a4f5267ed2c559baa30abdbf10a6b`:
71 files,187472079 bytes, all cloud files verified. Prefix
`experiments/direct_mil_press_graph/36554612243/`.

[Raw receipts](../../../reports/direct_mil_integration_staged/runs/36554612243),
[error profiles](../../../archive/reports/direct_mil_integration_staged/runs/36554612243/error_profiles.zip), and
[integration coverage audit](INTEGRATION_COVERAGE_AUDIT.md) preserve the evidence
and distinguish completed mechanisms from unmeasured architectural factors.
HOLD remains a development endpoint. The0.595 goal remains unmet.
