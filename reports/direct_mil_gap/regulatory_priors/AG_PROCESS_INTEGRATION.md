# Correcting the omitted AG regulatory graph

The earlier process probes instantiated `JointResponseCore` through the `hetero`
factory. They did not instantiate the regulatory region graph. Their results
cannot answer whether process activity improves the combined AG model. This was
an implementation omission. The standalone Actions result is retained, with its
scope corrected in [DIRECTED_ACTIVITY.md](DIRECTED_ACTIVITY.md).

The corrected probe uses `RegulatoryProcessCore`, a subclass of the complete
`ResidentTypedRegulatoryCore`. Its attachment guard rejects a heterogeneous-only
core. It retains both typed graph layers, the eight established gene relations,
occupancy and cis relations in both directions, element/context ATAC, histone and
binding encoders, measured-region evidence, and learned occupancy/cis gates.

The graph linked by the user documented 7,378 regions in the first pilot. This
check uses the reviewed element/context successor from Actions run
[36673106677](https://github.com/pvd232/rico-rebuild/actions/runs/36673106677):
5,738 deduplicated regions, 16,049 regulator-region edges, 6,377 region-gene edges
and 55 tracked regulators. The asset manifest is pinned to SHA256
`a03feb053398b3e9ae09005ddb407f8b3db2d5da784fb23dc92ab10e60ff7846`, and its
feature archive to
`77bccc5cabf62c6cf743988a0eb857c0983a9c94760f42e0f2dd0355cf8e9ff7`.
Canonical HGNC axes must match the existing identity assets exactly.

Process activity performs the previously documented directed state updates. Its
bounded learned message and the AG graph meet in the same student preactivation,
before the shared nonlinear prediction layers. All previously trainable
parameters remain trainable; teacher alignment remains at weight one. This is
joint predictive integration. It does **not** introduce source-supported
process-to-TF mechanistic edges, resolve the previously diagnosed cis amplification,
or establish that either branch generalizes. Those are separate questions.

The capped check compares AG-only continuation, AG plus real directed processes,
and AG plus the coverage-matched partial process rewiring. Each starts from the
same reviewed regulatory checkpoint and Adam state, with the same single FIT
update. The process input is calibrated using FIT only. A single update is an
integration check, not a trained-model accuracy experiment or model-selection
criterion. Every scored intervention reports TUNE and HOLD.

Required checks include original regulatory score replay; independent reference
parity with AG relations enabled and disabled; nonzero joint gradients through
AG encoders and process couplings; prediction sensitivity to process disabling
and separately disabling all four AG relations; exact restoration after the
AG control at saved-state level and float32 prediction tolerance; and CUDA
residency. The process-off and propagation-off controls
retain the saved weights and calibration. AG-relation disabling renormalizes
the remaining relation mixture, so it is a reliance intervention, not a unique
additive attribution. No TUNE/HOLD response is used for fitting or selection.

Execution is through `.github/workflows/direct-mil-regulatory-process.yml`,
dispatched via the registered regulatory workflow with `study=ag_process`.
The training/evaluation process has a hard 90-second cap. Machine-readable
execution, graph, score, gradient and checkpoint receipts are uploaded by Actions.
