# Can gradient updates recover the Family64 representation?

December 21, 2026. Direct exploratory CPU diagnostic following [the paired MIL experiments](GRAPH.md). This tests agreement with two fitted feature maps. It does not score response predictions or establish end-to-end performance.

## Inputs and method

Use the R1_100 inputs from the [score archive](archives/graph.zip) experiment. The saved input manifest was checked against both files before computing the diagnostic. The SHA-256 digests are also recorded under `prior` in the TUNE lock and `basis_source` in the noise report.

| Input | SHA-256 |
|---|---|
| work/priors.npz | 112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94 |
| work/sensitivity/R1_100/dependency.pt | 7901f848d745c1ab716c6cd403406a731ba4c9b1d215a7dd72e5283d01b9e3e3 |

Use rows 0 through 1702 as FIT and 1703 through 1784 as TUNE. The only targets are the 1,703 rows of `family_target`, the centered, whitened coordinates of measured FIT responses. The saved ridge maps enter only as comparators. No TUNE or HOLD response outcomes enter the diagnostic.

1. Work in float64. Standardize each input block using FIT means and population standard deviations. Floor each standard deviation at the larger of 1e−6 and 0.01 times the root mean square of its block's FIT deviations. Center again on FIT. For the primary map use all 6,766 annotations. For the auxiliary map concatenate the annotations, 128 PPI spectral coordinates divided by √0.125, and 128 CORUM coordinates. The rescaling preserves the existing relative emphasis on the PPI block.
2. Let A be the FIT rows of the resulting X, and let T be the column-centered FIT target. Start a linear layer at W₀ = 0. For each step use Wₖ₊₁ = Wₖ + Aᵀ(T − AWₖ) / ‖A‖₂², where the denominator is the squared largest singular value. This is full-batch gradient descent on half the sum of squared errors. The auxiliary diagnostic evaluated the equivalent prediction update with XAᵀ. No ridge penalty, fitted ridge weights or linear solve enters either update.
3. After each step standardize XW on FIT, then compare each TUNE row to the corresponding row of `family` or `control_family` divided by its original factor of 1.4 for the auxiliary map. Average row cosines. For the primary map compare the rankings of all FIT rows by cosine similarity for each TUNE query. Top-16 overlap is mean intersection size divided by 16. These are candidate neighbors for graph proxies, before the final learned retrieval model.

| Steps | Primary cosine | Nearest FIT matches | Top-16 overlap | Auxiliary cosine |
|---:|---:|---:|---:|---:|
| 1 | 0.996810 | 73/82 | 93.98% | 0.995967 |
| 2 | 0.999829 | 81/82 | 98.48% | 0.999838 |
| 3 | 0.999381 | 79/82 | 96.80% | 0.999009 |

At step two the RMS differences in standardized units were 0.018901 and 0.018289. The step sizes were 1.0755483174738051e−5 and 1.057431292383221e−5. Two steps gave the closest agreement among these three choices. The step count was chosen by inspecting agreement with the old representation. This is exploratory evidence for an initialization.

A separate one-step diagnostic removed the diagonal of the FIT annotation similarity matrix before forming FIT predictions and recomputing their standardization. The mean FIT cosine against Family64 fell from 0.995979 to 0.803470. This changes both the self contribution and feature scaling. It motivates checking generalization with cross-fitted FIT identities. It does not demonstrate target leakage into evaluation outcomes.

## Remaining test

Compare a frozen two-step map to the same initialization with gradients through the student, FIT donor identities and graph proxy similarities. Rebuild the teacher and avoid cached ridge-derived keys. Keep donor values, residual reliability, splits and seeds fixed. Separately account for the auxiliary control features, the program initialization and the training-only variable-projection regression before describing the entire system as ridge-free.
