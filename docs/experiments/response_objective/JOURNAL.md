# Response-objective research journal

## J000 — registration, before new training

The user requested a theoretical and empirical coefficient-source determination,
a complete executable loss definition, real-time FIT/TUNE term diagnostics,
reviewed code, and cumulative evidence-driven refinement. The prior control-key
model is retained only as a named comparator. Its previously reported graph
failure cannot be assigned to the intended observed-effect-key model.

Owned boundary: response_objective package, its focused tests, registered Actions
entry point, and this journal. Existing research_drafts/ is unrelated and preserved.
No previous measurement is rewritten. Protocol: [PROTOCOL.md](PROTOCOL.md).

Evidence already established: control_coefficients_fit encodes matched-control
means; coefficient_targets_fit encodes observed effects. The earlier controlled
initialization test removed the first-step graph gradient delay without recovery.
FIT and TUNE errors diverged under the old key path. Relevant preserved reports:
[feature derivation](../../../provenance/alphagenome_context_pair/fit_response_derivation.json)
and [learning audit](../ag_learning_audit.md).

Decision: compare key source before changing the teacher, readout, architecture,
or losses. Train fresh encoders so the old coordinate system cannot contaminate
the comparison. Measure all prospective losses but optimize donor KL only in v0.
Status: implementation and validation in progress; no new empirical claim yet.

## J001 — coefficient-source screen completed

Actions 36197607319, code cee4576e8a877a94db5f163b41fefadb9116fc6a:
9 fits, 180 updates each, 181 logged states per fit, both FIT/TUNE at every state.
The existing four graph tests and all eight new objective tests passed; Ruff and
Pyright passed. All 18 selected prediction matrices replayed bitwise. Viper
snapshot 3cfb242d32ed18b9f0df7ea39ffc5800bc408026d7f16d00b38f7112872f69a1,
81 cloud-verified files. The Stage 1 execution gate is now accepted for this scope.

| Donor input | Mean TUNE PD | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|
| Observed-effect SVD64 | 0.338295957 | 0.570389517 | 0.569780011 |
| No middle block | 0.337903468 | 0.571323209 | 0.570442739 |
| Matched-control SVD64 | 0.336879030 | 0.571173942 | 0.570609196 |

Observed-effect keys improve TUNE in all three seeds; mean gain 0.001416927.
They lower HOLD in all three seeds; mean difference -0.000829185. Conditional
paired perturbation-bootstrap 95% interval for HOLD difference is
[-0.002654159, 0.000761745]. This conditions on the selected, trained seeds and
is not an independent-test or model-selection-adjusted interval. Result:
semantic correction is supported as the proper effect feature; a performance
improvement is NOT established. No universal source superiority is concluded.

## J002 — geometry audit, no model refitting

The centered decoder Gram matrix is not identity: diagonal range 1.09436–8.24189,
off-diagonal Frobenius norm / total Frobenius norm 0.583259. Flipping alternating
coordinate signs together with decoder columns leaves decoded profiles exactly
unchanged but changes the legacy coefficient-Pearson teacher by mean row total
variation 0.0203985. Coordinate Pearson is therefore not a basis-invariant proxy
for decoded gene similarity in this actual artifact, not merely in a toy example.

Observed-coordinate reconstruction itself gives matched-gene PD 0.670471 on FIT
and 0.590729 on TUNE. The perfect coefficient-teacher readout gives global TUNE
PD 0.455463. This is a privileged reference, not an achievable upper bound. The
coefficient representation is lossy; raw donor values are not replaced by its
reconstruction in any preceding fit.

Evidence: [geometry and conditional intervals](../../../provenance/response_objective/stage1/geometry.json).

Decision before Stage 2: retain observed-effect keys (the intended effect semantics
and Stage 1 TUNE winner), and change ONLY the teacher's similarity geometry.
Compare coefficient Pearson, reconstructed-gene Pearson, and measured matched-gene
Pearson. Match average teacher entropy on FIT by a FIT-only scalar temperature;
freeze that temperature for TUNE. This controls concentration without consulting
validation labels. Train the same fresh encoder for 180 updates and the same three
seeds. The coefficient-teacher reference must reproduce Stage 1's observed-key
checkpoints and policies exactly. Loss weights remain KL-only; no reconstruction
term is added yet. This is the preregistered geometry stage, not a new architecture.
