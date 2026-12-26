# Isolating state matching in RICO

Proposed experiment · awaiting approval · no new fits launched.

## Question

Does matching perturbed cells to control cells in a comparable cellular state improve prediction because it changes the response residuals, because it changes the learned response basis, or both?

The teacher-cohort study held both mechanisms fixed. Replacing individual teacher observations with their perturbation mean retained 98.3% of the added-cohort gain. The matched interaction was +0.000253, with paired 95% interval [−0.000206, +0.000707]. That result does not test the value of single-cell response construction.

There is an older global-centering pilot in [October's experiment](../global_control_ablation_20261006/README.md): MIL HOLD decreased from 0.624489 to 0.618303 in one seed. The older architecture, selection protocol and lack of native verification make this motivation, not the answer for today's model.

## Intervention

Let x_i be the normalized expression of treated cell i. Let C be the fixed QC-selected control population, and let μ_C be its global expression mean. Project x_i and controls into the frozen control-program space by NNLS. The existing OT coupling determines weights w_ij over control cells for each treated cell.

State-matched residual: r_i^OT = x_i − Σ_j w_ij c_j.

Global-control residual: r_i^global = x_i − μ_C.

For a fixed FIT-fold response basis B, compute response coefficients z_i = r_i B using the existing projection convention. Recompute every response-dependent training artifact consistently from the assigned residual construction: per-perturbation coefficients, response dictionary, off-basis correction, and reliability estimates. Keep the independent gene priors and control-state inputs fixed. Refit the basis only in the designated arm.

## Matched comparisons

| Arm | Cell residuals | FIT response basis |
|---|---|---|
| A: current control | OT matched | OT fitted |
| B: residual contrast | Global mean | Same OT basis as A |
| C: total contrast | Global mean | Fitted on global residuals |

A − B measures the effect of changing residuals while holding their coordinate system fixed. B − C measures the contribution of the OT-derived basis conditional on global residuals. A − C measures the combined effect. If the residual and basis effects appear to interact, add the fourth cell, OT residuals with a global-derived basis, in a separate follow-up; the initial experiment does not require it.

Run the full 1,703-perturbation cohort with the mean-only teacher, the architecture from the teacher-cohort study, all three outer FIT folds, and seeds 123464–123466. Reuse A's nine native results only after exact compatibility checks. Expected work: two new arms × three folds × three seeds = 18 fresh fits. If an A run is incompatible, identify it before launching and obtain an exact replacement or state the additional work.

## Evaluation and diagnostics

Freeze the same gene panel, QC control population, normalizations, control programs, graph inputs, architecture, basis rank, optimizer, three FIT folds with their inner selection queries, and identical outer evaluation truth. The primary target is the original fixed evaluation target, never an arm-specific target. Original TUNE and HOLD remain sealed. Fit every response-derived operation on the retained development FIT rows; early stop on the same 82 inner queries per fold with min 8, patience 5, max 32. Evaluate outer scores only after checkpoint selection.

Print inner and outer Pearson-Δ together. Report per-query paired contrasts and 95% perturbation-resampling intervals conditional on fixed folds and seeds; break out the published 733 and additional 970. Record residual norms, split-half reliability, reconstruction error in a common gene space, response-basis overlap, and donor concentration. Check target-axis identity and the exact fixed basis hash in A/B; check that B/C global residual bytes match. Record time and peak GPU memory. Do not select a new configuration on outer scores.

Persist code under src, immutable native VIPER runs and source artifacts, the experiment journal, and a citation-resolved Inkscape visualization. Parallelize across three bounded Spot L4 workers, one per fold, after CPU source/compatibility checks. The user will approve the experiment before any provisioning or new training.
