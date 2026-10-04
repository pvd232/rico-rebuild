# Saved-prediction failure diagnosis, 2026-09-25

The unified panel contains several different failure modes. The strongest replacements fit the training responses and frozen teacher at least as well as legacy, but transfer less well. AG-MLP learns actively misleading held-out retrieval scores. AG-PPI has both lower training fit at the selected epoch and poor transfer. Neither a universal optimizer failure nor constant-embedding collapse explains the panel.

All selected-epoch numbers below are means over seeds 123460/123461/123462. The extended diagnostics cover all three seeds at selected epochs and canonical seed 123460 at the other checkpoints. Reconstruction from saved representations reproduced every evaluated saved coefficient and Pearson Delta exactly (maximum absolute errors both zero). No fitting or selection occurred.

## Training fit versus generalization

FIT coefficient correlation is the mean row correlation of leave-self-donor-out predicted versus observed 210D coefficients. It is an in-sample representation evaluation, not cross-validation. TUNE/HOLD columns use the benchmark mean row gene-space Pearson Delta. These are distinct metrics; their numerical difference is not a generalization-gap estimator.

| Arm | Epoch | FIT coefficient correlation | FIT own-teacher cosine | TUNE PD | HOLD PD |
|---|---:|---:|---:|---:|---:|
| baseline | 8 | 0.66183 | 0.73926 | 0.34769 | 0.57206 |
| aligned_legacy | 16 | 0.68456 | 0.83972 | 0.34781 | 0.57470 |
| raw_prior_mlp | 8 | 0.73635 | 0.85834 | 0.30399 | 0.49458 |
| genept_mlp | 8 | 0.65065 | 0.69406 | 0.29796 | 0.48322 |
| genept_ppi | 32 | 0.68688 | 0.73960 | 0.30951 | 0.50691 |
| genept_hetero | 32 | 0.72763 | 0.84050 | 0.30964 | 0.52287 |
| ag_mlp | 8 | 0.65312 | 0.67925 | 0.19521 | 0.30942 |
| ag_ppi | 16 | 0.61003 | 0.58379 | 0.28416 | 0.46845 |
| ag_genept_ppi | 16 | 0.64541 | 0.64529 | 0.29852 | 0.49318 |
| ag_pca_ppi | 32 | 0.65684 | 0.68904 | 0.28834 | 0.45847 |

The heterogeneous GenePT graph reaches FIT coefficient correlation 0.72763 versus legacy 0.68455. Its own-teacher cosine is 0.84050 versus 0.83972, and the true own teacher key ranks first for 67.83% versus 68.09% of FIT rows. Yet HOLD is 0.52287 versus 0.57470. Raw-prior MLP fits even more strongly (FIT correlation 0.73635; own key first for 84.75%) but scores 0.49458 HOLD. These failures do not primarily reflect inability to optimize the specified FIT objective.

Canonical-seed trajectories reinforce this distinction. Raw-prior MLP goes from FIT correlation 0.73548 to 0.75745 and teacher cosine 0.85707 to 0.95213 between epochs 8 and 32, while TUNE declines 0.30750→0.30124 and HOLD 0.48944→0.48383. AG-MLP FIT correlation improves 0.65598→0.74724 and teacher cosine 0.68030→0.92115, but HOLD remains 0.30367→0.31011. These are end-of-checkpoint replay measurements, which differ slightly from within-epoch averaged training logs.

AG-PPI is mixed: selected-epoch FIT correlation is only 0.61003. Canonical FIT improves 0.60988→0.67827 from epoch 16 to 32, while HOLD is effectively flat (0.46734→0.46779) and TUNE declines (0.28209→0.27961). More optimization improved training fit without resolving transfer in the tested interval. The PCA-PPI arm was still improving at the budget boundary; the bounded panel does not establish convergence for every graph arm.

## Retrieval score decomposition

These are fixed inference counterfactuals on existing checkpoints. Identity-only uses softmax(4 cos(z_query,z_FIT)); query-only uses softmax(5 cos(q,key)). Uniform averages all FIT coefficient memory and adds the unchanged query-specific predicted control shift. None were selected or trained separately.

| Arm | HOLD full | Query only | Identity only | Full − query only, descriptive 95% CI |
|---|---:|---:|---:|---|
| baseline | 0.57206 | 0.53237 | 0.52660 | +0.03969 [+0.03028, +0.04985] |
| aligned_legacy | 0.57470 | 0.53444 | 0.52660 | +0.04027 [+0.03043, +0.05043] |
| raw_prior_mlp | 0.49458 | 0.47563 | 0.46987 | +0.01895 [+0.01107, +0.02671] |
| genept_mlp | 0.48322 | 0.47680 | 0.47657 | +0.00642 [-0.00132, +0.01456] |
| genept_ppi | 0.50691 | 0.50649 | 0.50123 | +0.00042 [-0.00734, +0.00801] |
| genept_hetero | 0.52287 | 0.51062 | 0.50239 | +0.01225 [+0.00476, +0.01988] |
| ag_mlp | 0.30942 | 0.35041 | 0.35850 | -0.04099 [-0.04875, -0.03374] |
| ag_ppi | 0.46845 | 0.47000 | 0.47659 | -0.00156 [-0.00872, +0.00537] |
| ag_genept_ppi | 0.49318 | 0.49233 | 0.49571 | +0.00085 [-0.00627, +0.00807] |
| ag_pca_ppi | 0.45847 | 0.46260 | 0.46520 | -0.00413 [-0.01182, +0.00320] |

Uniform scores 0.21965 TUNE and 0.37026 HOLD. AG-MLP full scores 0.19521/0.30942, below uniform on both splits. Its HOLD deficit versus uniform is −0.06084 [−0.07884, −0.04146], with all three seeds negative. Both learned scoring branches are weak individually; combining them worsens the result. This is stronger evidence of harmful generalization than merely failing to beat legacy. Conversely, the heterogeneous graph has useful complementary branches: full beats query-only by +0.01225 [+0.00476, +0.01988] and identity-only by +0.02048 [+0.01081, +0.03004].

## Geometry, retrieval quality, and amplitude

For each held-out query, donor-response association is Pearson correlation across FIT donors between a retrieval score and observed global-delta gene correlation to that donor. Observed FIT donor deltas are not corrected with the query-specific predicted control shift. This is a biological donor-ranking diagnostic, not the exact latent retrieval training objective. FIT donor-response diagnostics use coefficient space, so their numerical values must not be compared directly to TUNE/HOLD gene-space associations.

| Arm | HOLD identity score/response association | HOLD query score/response association | Top donor observed response correlation | Effective donors, entropy | Prediction variance / truth variance |
|---|---:|---:|---:|---:|---:|
| aligned_legacy | +0.28813 | +0.22946 | 0.41564 | 241.1 | 0.2561 |
| raw_prior_mlp | +0.20925 | +0.10598 | 0.31212 | 372.6 | 0.1521 |
| genept_ppi | +0.23995 | +0.21807 | 0.35201 | 182.1 | 0.2505 |
| genept_hetero | +0.26758 | +0.21706 | 0.35203 | 220.6 | 0.2077 |
| ag_mlp | -0.04676 | -0.14871 | 0.08174 | 431.8 | 0.0593 |
| ag_ppi | +0.21678 | +0.10692 | 0.25837 | 292.2 | 0.1546 |
| ag_genept_ppi | +0.21656 | +0.16391 | 0.30978 | 231.0 | 0.1946 |
| ag_pca_ppi | +0.17929 | +0.11938 | 0.27071 | 259.1 | 0.1577 |

AG-MLP has negative donor-response association on HOLD for both identity (−0.04676) and query (−0.14871), compared with +0.28813/+0.22946 for legacy. Its attention-weighted donor response correlation is 0.07693, slightly below the uniform-donor reference 0.08012; the top donor averages only 0.08174. It is learning FIT identities without recovering useful held-out response neighbors. TUNE also exposes the problem: identity/query association −0.00368/−0.07334.

This is not general constant-embedding collapse. For the heterogeneous graph, HOLD/FIT total embedding variance is 0.9901 (identity) and 1.0341 (query), with HOLD mean pairwise identity cosine 0.0383 and stable rank 7.16. AG-PPI has identity variance ratio 0.9746, and AG-MLP 0.7657 rather than near zero. AG-PPI does map queries extremely close to training-query representations (mean nearest-FIT query cosine 0.9837 versus legacy 0.8592), while its top donor has much poorer observed response correlation (0.2584 versus 0.4156). Geometry can be smooth and populated while biologically misaligned.

Attention concentration alone also fails to explain the ranking: GenePT-PPI uses fewer effective donors (182) than legacy (241) but performs worse. Heterogeneous GenePT uses 221. Legacy nevertheless allocates more mass to its top donor on average (9.12%, versus heterogeneous 5.82%). The representation, score calibration, and selection of the right donors interact.

The fixed auxiliary weight does not imply matched contribution after replacing the representation. On HOLD, row standard deviations of identity versus query logits are 0.655/0.972 for legacy, 1.045/1.006 for heterogeneous GenePT, and 1.558/1.139 for AG-PPI. The auxiliary identity geometry dominates the latter more strongly despite identical nominal coefficients. This is an objective/scorer compatibility issue worth distinguishing from a verdict on the underlying biological features.

Predictions are underdispersed across perturbations. Between-perturbation gene prediction variance / truth variance is 0.2561 for legacy, 0.2077 for heterogeneous GenePT, and 0.0593 for AG-MLP. Mean centered prediction/truth row norm ratios are 0.4860, 0.4456, and 0.2574, respectively. This is a descriptive symptom, not proof that scalar rescaling can fix Pearson Delta: Pearson correlation is invariant to positive row scaling, and the model also adds a query-specific shift.

## Failure coverage and teacher-oracle limitation

Losses are broad across response magnitudes. Relative to legacy, heterogeneous GenePT loses HOLD PD by 0.03190, 0.05015, 0.06287, and 0.06227 across increasing observed response-norm quartiles; all four descriptive paired intervals exclude zero. AG-MLP losses are 0.20999, 0.25843, 0.27737, and 0.31462. Thus weak-response noise or a small low-signal subgroup does not account for the ranking. Quartiles are post-evaluation within-split descriptive bins, not selection criteria.

Using the true frozen teacher key as the FIT query, excluding self donors, yields coefficient correlation 0.63741 and MSE 0.02375 under the fixed query-only temperature. It is a reference for that scorer, not an upper bound: the full student models can exceed it by optimizing a different mixture and using their auxiliary identity scores. The teacher key alone averages roughly 843 effective donors at temperature 0.20, so exact teacher alignment is not equivalent to optimal coefficient reconstruction. No held-out teacher-key target was inferred or invented.

Paired intervals resample both seeds and perturbation rows. They are descriptive; they omit model-selection uncertainty, dependence among biological targets, and repeated HOLD reuse. These diagnostics support transfer failure, harmful AG-MLP score generalization, and scorer/representation mismatch; they do not identify a single causal implementation defect or establish that the literature architectures fail.

Source: `direct_mil_unified_failure_diagnostic_2026-09-25.json`; script SHA256 `d7a40014f5e8eb37a08c8ef377c21c7b3d64369f68a5a995d6c9d37f37d2fbdb`.
