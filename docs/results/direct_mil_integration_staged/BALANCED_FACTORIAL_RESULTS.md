# Teacher/graph interaction under the current learned scorer

The canonical matched test finds a small positive HOLD interaction, with mixed
TUNE/HOLD evidence for the graph. It does not identify a large teacher/graph
interference penalty that would explain the remaining gap to0.595.

All four arms use the locked C304 scorer, biological176, student seed123460,
16 epochs, identical initialization/batch/mask streams,20% donor withholding,
VarPro, optimizer/loss settings, gain1 and shift ridge10000. Both teachers trained
25 epochs in the same aligned input/response frame. The two factors are the
original versus merged teacher package, and graph+GenePT off versus on.

| Arm | TUNE PD | HOLD PD |
|---|---:|---:|
| Original aligned teacher, graph off (A_context) |0.365326919|0.587538122|
| Merged teacher, graph off |0.367134079|0.589719984|
| Original aligned teacher, graph+GenePT |0.364787394|0.587676976|
| Merged teacher, graph+GenePT (frozen C16) |0.366626606|0.590142128|

| Conditional effect | TUNE PD change | HOLD PD change |
|---|---:|---:|
| Teacher package, graph off |+0.001807160|+0.002181862|
| Teacher package, graph on |+0.001839212|+0.002465153|
| Graph+GenePT, original teacher |−0.000539525|+0.000138854|
| Graph+GenePT, merged teacher |−0.000507473|+0.000422144|
| Interaction |+0.000032052|+0.000283291|

Interaction is PD(both)−PD(teacher_only)−PD(graph_only)+PD(A_context).
The combined HOLD gain over A_context is0.002604007. The graph lowers TUNE with
either teacher; the TUNE-selected arm is teacher-only. No baseline replacement
was made. A single matched seed does not establish general synergy.

A_context uses the ORIGINAL TEACHER with the CURRENT scorer/training recipe.
It is not the original A checkpoint or a direct measurement of its original
H176-to64/additive-scorer recipe. This distinction prevents attributing different
scorer/regularization settings to the teacher factor. The merged teacher factor
still combines Control64, full176+Control64 FiLM and fading response anchoring;
those individual mechanisms remain unisolated.

## Verification and artifacts

Run [36555453915](https://github.com/pvd232/rico-rebuild/actions/runs/36555453915),
source `a3104c2`, completed successfully on L4. Three fresh fits plus exact reuse
of the frozen both arm. Fresh graph-on/off states and queries agree exactly;
teacher keys differ as intended. All four saved checkpoints replay exactly in
a separate process, with immutable input checks and maximum prediction error0.
TUNE ranking was frozen before new HOLD evaluation.

Viper snapshot `763e6779a6fb061e2efadb696d147a68c6fc55abaee066c3e91b4069c7abbf5a`:
63 files,186517903 bytes, all verified. Prefix
`experiments/direct_mil_press_graph/36555453915/`.
[Raw receipts](../../../reports/direct_mil_integration_staged/runs/36555453915),
[per-perturbation error profiles](../../../archive/reports/direct_mil_integration_staged/runs/36555453915/error_profiles.zip),
[coverage audit/protocol](INTEGRATION_COVERAGE_AUDIT.md).

The most direct untested architectural deviation is the FiLM input boundary:
the original plan specified Family64+Control64 for modulation, retaining
interaction112 in the additive pathway. The implemented gamma uses all240
conditioning dimensions. A matched restricted-FiLM teacher25 test would examine
that difference without changing the learned C304 scorer or upstream biology.
This is a hypothesis for a subsequent patch, not a measured explanation or a
promise of reaching0.595. Constant/fading/no-anchor and individual regularizer
effects also remain open as itemized in the audit.
