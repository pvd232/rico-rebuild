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

The [original graph report](https://github.com/pvd232/rico-rebuild/blob/fcb9f4666d8670020669bc8b94ade969649ef873/reports/direct_mil_gap/regulatory_graph/RESULTS.md) documented 7,378 regions in the first pilot. This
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


## Completed Actions check

[Run 36705925964](https://github.com/pvd232/rico-rebuild/actions/runs/36705925964),
[job 109856041156](https://github.com/pvd232/rico-rebuild/actions/runs/36705925964/job/109856041156),
completed successfully at code
[`8e764516`](https://github.com/pvd232/rico-rebuild/commit/8e7645160fb7e860b80f125d285e939832849e8f).
The complete training/evaluation process took **38.047 seconds**. Peak allocated
CUDA memory was **12,950,113,792 bytes**. The three saved models, optimizer states
and diagnostics are in the
[Actions artifact](https://github.com/pvd232/rico-rebuild/actions/runs/36705925964/artifacts/11091846869).
The [receipt](../../../../archive/reports/direct_mil_gap/regulatory_priors/ag_process_v1/github_receipt.json) records the artifact digest,
checkpoint hashes, source revision and local result hashes.

Both branches are numerically active. In the real-process arm, gradient norms
were 0.010054 for the region encoder, 0.0000220 for the occupancy encoder,
0.0002557 for the cis encoder and 0.0000270 for the process relation couplings.
Maximum total gradient norm across arms was 0.210340; no clipping occurred.
On HOLD, disabling the process input changed predictions by RMS 0.000542854;
disabling all four AG relations changed them by RMS 0.00326230. This confirms
use of both paths, not benefit from either path.

The regulatory checkpoint replay and independent reference parity for AG
relations on/off passed. Real and rewired process coverage and initial FIT
median contribution scale matched. State restoration after the AG intervention
was exact; the largest prediction replay difference was 2.38419e-7, consistent
with float32 CUDA reduction variation. An earlier attempt failed a bitwise
prediction-equality assertion at that same scale. That failed attempt is linked
in the receipt; it is not represented as a completed comparison.

All results below use the same evaluated readout. The fixed single update and
initial random process readout differences preclude a generalization claim.

| Arm / checkpoint intervention | TUNE PD | HOLD PD |
|---|---:|---:|
| Original reviewed AG checkpoint | 0.662339772 | 0.618187951 |
| ag_continuation — one update | 0.662364288 | 0.618147340 |
| directed — one update | 0.662278590 | 0.618169949 |
| directed — process input disabled | 0.662365447 | 0.618148004 |
| directed — process propagation disabled | 0.662285184 | 0.618177112 |
| directed — AG relations disabled | 0.661927040 | 0.618875215 |
| rewired — one update | 0.662280547 | 0.618195824 |
| rewired — process input disabled | 0.662365366 | 0.618147968 |
| rewired — process propagation disabled | 0.662284930 | 0.618198387 |

Real minus rewired evidence is -0.000001958 on TUNE and
-0.000025875 on HOLD. Thus the correction establishes joint
execution, not an advantage from the correct process graph. Disabling the AG
relations increases HOLD here, consistent with the earlier diagnosed regulatory
branch problem. One update does not resolve that issue or identify a unique
source of harm.

The raw [comparison](../../../../archive/reports/direct_mil_gap/regulatory_priors/ag_process_v1/comparison.json) includes every initial score,
FIT monitor, individual loss, signed loss pressure, gradient, optimizer update,
ablation and checkpoint hash. Per-perturbation scores are archived as well.

**The agreed mechanism work remains open.** See
[PLAN_RECONCILIATION.md](PLAN_RECONCILIATION.md) for the precise omitted source
layers and downstream routes. No additional accuracy run is queued by this
correction. This check must not be cited as completion of machinery-to-expression
modeling.
