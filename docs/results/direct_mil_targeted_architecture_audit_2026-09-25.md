# Direct MIL targeted architecture audit — 2026-09-25

Base: `3fcec79731374da369a72783a24c673f0efe1cc0`.
Test implementation: `61e638b9c5e7781b8b9175d2ee9393dd2f8aa28e`.
[Successful Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/36146908076).
GPU panel runtime: approximately 43 seconds, 14:21:19–14:22:02 UTC.
All scores below are Step02. K=1, pinned 1500 control stack, PPI112, frozen teacher, raw memory, seeds, initialization and eight student epochs were matched. No final-model promotion performed.

## Matched test

| Arm | TUNE PD | HOLD PD | HOLD change |
|---|---:|---:|---:|
| Existing baseline | 0.3477066411 | 0.5726365769 | — |
| Exact training/deployment scorer alignment | 0.3477430574 | 0.5723165663 | -0.0003200107 |
| Alignment plus gene-level correlation objective | 0.3476981148 | 0.5724384295 | -0.0001981474 |

TUNE selected the aligned arm before HOLD was opened. Both HOLD paired bootstrap intervals for differences include zero; these intervals capture perturbation sampling only, not model/seed uncertainty. Neither arm establishes an improvement. Baseline HOLD reproduces the frozen canonical result within 2.88e-9.

The gene-objective arm replaces only the weighted coefficient-correlation loss with weighted gene correlation; coefficient MSE and identity alignment remain. Its FIT shift is predicted through the existing control and shift models, but those upstream FIT predictions remain in-sample. This is not a cross-fitted intervention.

## Confirmed inconsistencies

1. The unified product-space embedding is an exact reparameterization of the family-weighted scorer. It retains the same fixed relative family weighting and the original training/deployment mismatch. It simplifies representation; it is not a new predictive mechanism.
2. The earlier FW4 parity experiment was not truly aligned: it trained at T=.06 and inferred at T=.20. This audit tests T=.20 and FW=4 on both sides.
3. Coefficient row-correlation is not gene Pearson Delta. It also depends on coefficient-basis orientation through coordinate mean-centering. The direct replacement tested here did not improve HOLD at the existing weight/budget.
4. The prior joint-teacher arm simultaneously changed cosine identity loss to normalized-vector MSE and dropped coefficient correlation. For 128D unit vectors, that MSE is (1-cos)/64. It does not isolate the effect of jointly training the teacher.
5. Family64 ridge is fitted on FIT response targets and its in-sample predictions are used as FIT student descriptors. TUNE/HOLD descriptors are out-of-sample. This is a stacked generalization mismatch, not evidence of HOLD-label leakage. Donor self-masking does not remove it.
6. Step03 constructs FIT base predictions with observed control state and true shift, whereas TUNE/HOLD use predicted control and predicted shift. Its FIT residual targets therefore exclude shift-prediction error present at deployment. This issue is specific to Step03; it does not explain the entire Step02 shortfall.
7. Family64 per-coordinate standardization equalizes FIT variance across strong and weak predicted axes. Whether this materially amplifies noise requires FIT leave-one-out reliability diagnostics.

## Diagnostic evidence

All oracle replacements below use TUNE truth only to locate error; they are not deployable models or certified upper bounds.

| Response coefficients | Control shift | TUNE PD |
|---|---|---:|
| Predicted | Predicted | 0.3477066 |
| Predicted | None | 0.3433614 |
| Predicted | Observed (oracle) | 0.3942541 |
| Observed coefficient target (oracle) | Predicted | 0.5915642 |
| Observed coefficient target (oracle) | Observed (oracle) | 0.5987528 |

Response prediction is the larger error source in these counterfactuals. Reconstruction with observed coefficients and shift still differs materially from truth, so these coordinate targets should not be mistaken for exact gene responses. TUNE and HOLD have different score levels; do not transfer these oracle numbers to a HOLD ceiling.

At the baseline's first batch, gradient norms with respect to student output were: coefficient MSE 0.00797, weighted coefficient correlation 0.02337, identity alignment 0.08809, and hypothetical weighted gene correlation 0.01673. Identity alignment is strongest at initialization. This is a first-batch diagnostic, not proof that it dominates throughout training or that lowering its weight helps.

## Ranked next decisions

- Preserve the baseline while evaluating one focused Family64 generalization diagnostic: ridge leverage, FIT in-sample versus PRESS/leave-one-out predictive quality, and per-axis reliability. If the gap is large, test a student query descriptor formed out of sample. A fixed-basis PRESS calculation does not cross-fit every upstream target transformation; document its scope.
- If Step03 is retained in the final architecture, train its correction on deployment-like FIT predictions. Out-of-fold upstream predictions are preferable to simply using in-sample predicted controls.
- Keep K=1 and additive teacher fusion for now. Current evidence does not justify additional variants.
- Before the actual final freeze, export an executable checkpoint including student/teacher weights, PPI PCA transform and input scaling, exact retrieval arrays, response decoder, and the selected shift-map parameters. Pin prediction hashes and specify Step02 versus Step03.

This audit saved the exact teacher/student states, current split features, keys and predictions under:
`/home/machina/rico-controlstate-stopping-experiment/targeted_architecture_audit/36146908076-1`.
Compact diagnostic JSONs are also Actions artifacts. These saved split features are not a complete arbitrary-query preprocessing export.

Teacher selected for the reproduced inference is epoch 25, FIT LOO coefficient correlation 0.7389171719551086. The old freeze's 0.7412300705909729 diagnostic came from another replay; it should not be attached to this checkpoint.

Moving from the reproduced Step02 score to 0.62 requires +0.0473634. No tested change in this panel supports claiming that gain is available. HOLD is developmental because it has been inspected throughout the project.
