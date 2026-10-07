# Projection release and plain-cosine probe: results

**Completed; no promotion or extension.** All eight results are negative against the exact learned-fusion reference, which replayed at **0.588050241 HOLD**. At matched epoch16, retaining the fixed projection reaches **0.568013420 HOLD**, unfreezing it **0.554942335**, and a fresh nonlinear projection **0.539274062**. The previous frozen production candidate remains **0.590255683 HOLD**, unchanged.

The fixed/unfrozen arms start with exactly the same function, source encoder, student initialization and teacher checkpoint. Unfreezing costs **0.013071085 HOLD**, despite better FIT loss. This tests release of the fixed mapping directly; it does not establish that every neural replacement must fail. The experiment ran through [GitHub Actions36359200027](https://github.com/pvd232/rico-rebuild/actions/runs/36359200027) on **mantra-rico-l4, NVIDIA L4**. No fitting or prediction ran locally.

## What was tested

First put the projected embedding directly into the same cosine term used by Family64, with temperature0.2, biological weight4 and all1427 FIT donors. A frozen-student screen compared the first144 coordinates with all176. TUNE selected all176 before fitting any new student.

Then jointly train the source encoder and student under three176-D projections: fixed affine; the identical affine made trainable; a fresh288→128→176 GELU network. The nonlinear network consumes the same learned-fusion256 + physical-PPI32 source representation and uses no response-ridge/PCA mapping. Each arm uses the same dropout0.1, weight decay0.001, symmetric donor-distribution consistency weight0.05, encoder learning rate3e−5 and student/projection learning rate3e−4. The source encoder is trainable in every arm, including the fixed-projection control.

Core loss remains coefficient MSE1 + coefficient-correlation loss0.2 + FIT teacher-cosine loss1. Two stochastic passes are averaged before adding the consistency penalty. All three implementations passed an exact core-loss comparison against the canonical implementation, self-donor exclusion checks and nonzero source/projection-gradient checks.

Teacher weights remain frozen during joint training; teacher keys refresh at each epoch and every saved checkpoint using the current common176 identity. Fixed/unfrozen use the same existing teacher. The fresh nonlinear arm first fits its own teacher conditioning for10epochs on FIT, so its comparison includes that necessary teacher change. Every eligible arm supplies its same current176 identity to student and teacher, with the selected cosine view for similarity. No old Family64 enters those numerical paths.

The existing response SVD, FIT donor values and targets, decoder, cluster control predictor, ctrl19/control20 and gene-shift regression stay fixed. Source ownership/coverage is unchanged from the exactly replayed no-AlphaGenome fusion. Pending global identifier corrections remain documented in [FUSION_CLOSEOUT_RESULTS.md](FUSION_CLOSEOUT_RESULTS.md).

## Every completed result

All rows use seed123460 and **historical_treated_current_controls_v1** truth. Step02=Step03 because the existing identity readout is unchanged. The original0.574751 score used different truth and is not this table's comparison denominator.

| Arm | Student retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ HOLD vs fusion0.588050 | Δ HOLD vs production0.590256 |
|---|---|---:|---:|---:|---:|---:|
| Exact learned-fusion reference replay; legacy Family64 paths retained | No | 0.359344051 | 0.588050241 | 0.588050241 | +0.000000000 | -0.002205442 |
| Frozen student: cosine on144 coordinates | No | 0.336151526 | 0.555759037 | 0.555759037 | -0.032291204 | -0.034496646 |
| Frozen student: cosine on176 coordinates | No | 0.340418972 | 0.564521515 | 0.564521515 | -0.023528726 | -0.025734168 |
| Fixed ridge-derived projection @8 | Yes | 0.343507738 | 0.567586287 | 0.567586287 | -0.020463954 | -0.022669396 |
| Fixed ridge-derived projection @16 | Yes | 0.344733629 | 0.568013420 | 0.568013420 | -0.020036821 | -0.022242263 |
| Same projection, trainable @8 | Yes | 0.328214413 | 0.552456624 | 0.552456624 | -0.035593617 | -0.037799059 |
| Same projection, trainable @16 | Yes | 0.331685445 | 0.554942335 | 0.554942335 | -0.033107906 | -0.035313348 |
| Fresh nonlinear projection, no response ridge @8 | Yes | 0.319102372 | 0.535775417 | 0.535775417 | -0.052274824 | -0.054480266 |
| Fresh nonlinear projection, no response ridge @16 | Yes | 0.323472159 | 0.539274062 | 0.539274062 | -0.048776179 | -0.050981621 |

The strongest TUNE arm is the fixed projection at16. Its increase from8 is only0.001226 TUNE and0.000427 HOLD. The unfrozen and nonlinear arms remain well below that matched control. No branch was extended or promoted; no HOLD-based parameter choice was made.

## What the diagnostics say

At16, unfreezing improves FIT coefficient row correlation **0.718025→0.745590**, but worsens TUNE coefficient correlation **0.589095→0.564307**. Core FIT loss improves **0.260045→0.212577**. The fresh nonlinear projection fits FIT more closely still, with coefficient correlation **0.756707**, but TUNE correlation is **0.550837**. The added flexibility and this regularization recipe did not generalize.

Fixed versus unfrozen query-only HOLD is **0.534906→0.534026**, a change of only **−0.000881**. Full retrieval changes **0.568013→0.554942**, or **−0.013071**. This supports investigating biological similarity and its interaction with response retrieval, rather than treating the fixed student projection as the sole bottleneck. It is not an additive causal decomposition: teacher keys also regenerate from the changed identity.

The projected FIT identity's centered stable rank falls from **22.29** fixed to **12.04** unfrozen and **5.78** nonlinear. HOLD entropy-effective donor count falls from approximately**378 to264 to218**. These are measured changes in geometry and concentration; all1427 donors remain available. A smaller effective support or rank alone is not proof of causation or a reason to force uniform weights.

| Arm | FIT coefficient corr | TUNE coefficient corr | FIT teacher cosine | FIT student stable rank | FIT student pair cosine | Query-only HOLD | HOLD effective donors | HOLD top1 mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen student: cosine on144 coordinates | 0.708824 | 0.581534 | 0.885087 | 10.022 | 0.034396 | 0.527420 | 521.53 | 0.062147 |
| Frozen student: cosine on176 coordinates | 0.707900 | 0.587034 | 0.885087 | 10.022 | 0.034396 | 0.527420 | 481.42 | 0.072538 |
| Fixed ridge-derived projection @8 | 0.702239 | 0.586847 | 0.716750 | 5.847 | 0.060039 | 0.536052 | 421.52 | 0.055961 |
| Fixed ridge-derived projection @16 | 0.718025 | 0.589095 | 0.812784 | 6.315 | 0.039057 | 0.534906 | 377.94 | 0.066273 |
| Same projection, trainable @8 | 0.731981 | 0.558821 | 0.780992 | 5.317 | 0.032105 | 0.532679 | 282.01 | 0.048382 |
| Same projection, trainable @16 | 0.745590 | 0.564307 | 0.854106 | 6.090 | 0.026892 | 0.534026 | 264.12 | 0.056737 |
| Fresh nonlinear projection, no response ridge @8 | 0.749659 | 0.543185 | 0.813198 | 6.676 | 0.111206 | 0.526139 | 226.11 | 0.045934 |
| Fresh nonlinear projection, no response ridge @16 | 0.756707 | 0.550837 | 0.874359 | 7.512 | 0.123529 | 0.528324 | 217.99 | 0.053549 |

Full core-loss histories, FIT consistency penalties, donor entropy/concentration, and biological/response logit means and standard deviations are in the saved results. TUNE teacher cosine and identity loss are null because no privileged TUNE teacher target exists. Inherited `family_logit` fields describe the new cosine term here.

## Verification, legality and provenance

- **FIT fitting YES; TUNE selection/diagnostics only YES; FIT+TUNE refit NO; new-arm HOLD response access before prediction freeze NO.** HOLD is a previously inspected diagnostic split, not a fresh untouched test cohort.
- The exact0.588050 reference replay passed with maximum error0.0. Fixed and unfrozen initial projections also match with error0.0. Folding the original staged float32 ridge/PCA into a differentiable affine creates a measured feature rounding difference of1.955e−5; this affects both matched arms equally and is disclosed.
- Every new source-encoder/projection checkpoint, regenerated teacher-key array and FIT/TUNE/HOLD prediction replayed in a fresh process with maximum error0.0.
- Source commit: `746ccbedd0082581a246869a1d03760706887735`.
- GitHub Actions run: `36359200027`.
- Viper revision: `e8e538b4b63fa86fd988aa5946a380f0a2706a838281e910c0b4035642e1b6b4`; all103 files verified,566783851bytes.

The shared data adapter retains `student_projection_ridge` and `student_projection_PCA` hashes as inherited reference provenance even for the nonlinear row. Those are **not active nonlinear projection weights**: that branch constructs only a fresh MLP plus FIT normalization; its teacher receives the MLP output. The common adapter reads reference metadata before overriding student features and teacher keys. Raw receipts are preserved, and the aggregate explicitly marks these two hash fields as reference-only for nonlinear computation. Source PCA preprocessing and the separately frozen response/control regressions remain deliberate dependencies.

All checkpoint, teacher, projection, input and HOLD prediction hashes appear in [all_arm_accounting.json](../../../archive/reports/direct_mil_gap/projection_probe/all_arm_accounting.json). Original protocol, TUNE freeze, checks and cloud receipt are in [the run receipts](../../../archive/reports/direct_mil_gap/projection_probe/36359200027-1). The separate [diagnostic manifest](../../../archive/configs/direct_mil_projection_probe_investigation_2026-09-27.json) records no promotion.

The previous frozen production configuration remains unchanged at SHA256 `2e82bcd35993688671e2a5d564000987ee8af0c51e78e9672b748b553fd9dcc9`. This bounded probe provides no evidence that simply unfreezing or replacing ridge restores the missing performance. It does not rule out other objectives, teacher-training schedules or regularization schemes.
