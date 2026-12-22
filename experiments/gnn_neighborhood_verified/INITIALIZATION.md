# G · Response-informed student initialization

The primary comparison is G minus U in mean per-query Pearson correlation on all 82 TUNE responses after reliability adjustment at epoch 16. Use seed 123464 and the same 224 student updates. This single-seed pilot uses native runtime checks. HOLD labels remain sealed.

## What changes

U initializes the student projection with the top 256 singular directions of the FIT annotation matrix. G replaces this one parameter before the first student update. The teacher and its covariates retain U's initialization. Neither student receives the extra neighborhood losses in B through F. Both keep the original masked graph reconstruction objective.

G centers each of the 5,000 response columns across the 1,703 FIT rows, extracts the top 256 principal component scores and orients each so its largest absolute entry is positive. With the model's scaled FIT annotations X and these scores Y, initialize W to zero and repeat the following twice.

    W ← W + Xᵀ (Y − X W) / ‖X‖₂²

Here the denominator is the squared spectral norm. Divide each column of W by the population standard deviation of its projected FIT coordinate. The earlier two-step experiment motivates the solver. This 256-dimensional response basis differs from the archived 64-dimensional target and uses no Family64 features.

The map is fitted in sample using FIT labels. A FIT row therefore contributes to its own starting coordinates, even when its donor value is masked during subsequent training. This is an exploratory test of supervised initialization. Generalization is evaluated on TUNE. The 403 unsupported annotation features stay zero under the [existing correction](../mil_residual_20261221/MASK.md).

## Checks

The two initialization records must match after removing the unequal step_weight hashes. Check optimizer groups, teacher keys and cell draws, masks, noise, RNG states, and learning rates against U. Model updates may diverge from the first step. Confirm no extra neighborhood loss. Check support masks from initial and final weights in both arms. Recompute correlations from saved predictions in float64.

Run controller.sh from the repository root via its repository-relative path with inputs/gnn_init prepared for a fresh worker. After paired collection run the module experiments.gnn_neighborhood_verified.compare_g. The historical protocols in this directory apply to their original arms.
