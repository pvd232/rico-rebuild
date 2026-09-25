# Asymmetric-input Hopfield: cross-fitted Family64

## Execution and exact model identity

Training and independent replay completed successfully in GitHub Actions run `36084977206`, job `107914725601`, at source commit `81bdaabafb97a5492fbf84d9ec19d23e6e9c7d2c`. Input audit `36084692126` preceded training. A post hoc read-only diagnostic completed in run `36085139446`, job `107915234867`; its workflow commit is `4a9bd2b6a3a826e9b73b82b190eced107cbd74c1` and it explicitly checked out the training source commit. Numerical results below were read from the completed `OOF_ARM`, `OOF_FINAL`, `OOF_VERIFIED`, and `OOF_DIAGNOSTIC` logs.

This is the original **asymmetric-input** model from run `36057834028`, source commit `eb529e1f417c624309a1c8c820838e27fcec9244`, not the separate-key/query-head model from run `36053151009`. A single shared HopfieldEncoder consumes:

- Query: `[0 Control64; 0 Response64; Family64]`.
- Memory key: `[0 Control64; observed Response64; Family64]`.

The original asymmetric model's previously reported HOLD score was `0.5707383155822754`. No new HOLD evaluation was performed in this study. Its canonical TUNE score `0.33413437008857727`, epoch 60, top-k 1200, adaptive_moderate regime, and selected encoder tensors were reproduced **exactly**. The retrained state hash equals the original `e5c55de767787a393227f0b633214674027ad68336ddf35a7e7dafd0d73875da` and maximum state difference is zero.

This TUNE baseline is specific to the asymmetric-input model. It must not be confused with the approximately 0.338318 TUNE of the three-block symmetric model.

## Prespecified controlled comparison

The experiment uses 1,427 FIT and 357 TUNE perturbations. Five fixed perturbation-level folds are generated with NumPy seed 123457. The first two folds contain 286 queries and 1,141 support donors; the other three contain 285 queries and 1,142 support donors. Fold assignment is identical across arms and optimization seeds 123457, 123458, and 123459. Fold assignment digest: `6e7b7872b08c9e26824a0b61447ebbebdbc0b5d620a980fb2855bb5673be3917`.

Three arms were declared before training:

1. **Historical:** exact original all-FIT training, with each query's own donor masked and original full-FIT Family64.
2. **Fold-bank control:** original full-FIT Family64, but each query fold is excluded from its donor bank.
3. **Cross-fitted Family64:** the same fold-restricted banks, with grouped ridge and source/output normalization fitted using only the support folds. Both queries and support keys use the same fold-specific Family64 mapping.

For the two fold arms, losses from all five query folds are weighted by query count and accumulated before one optimizer update. Every FIT query therefore contributes once per update. All arms receive 90 optimizer updates from paired identical initial encoder states. The matched fold-bank control separates changing the donor pool and gradient computation from changing the Family64 construction.

The encoder remains HopfieldEncoder(192, 384, 128). The loss remains FIT response-coefficient-neighborhood donor KL, with logit temperature 0.041 and teacher temperature 0.043. Teacher top-k is 1600 capped to the allowed bank. The teacher distribution is renormalized over allowed donors in each fold. AdamW uses learning rate 0.0002, weight decay 0.001, fused=True, and gradient norm cap 5. No reconstruction objective, additional encoder head, learned value head, graph, or query Response64 predictor is introduced.

The four prior blocks remain gene_family (8810 dimensions), ppi_spectral (128), grn_ppr_src (256), and corum (128). Grouped-ridge scale is 100000, PPI penalty ratio 0.125, and other block ratios 1.0. The target is direct-whitened SVD64 in the existing full-FIT response coordinates. The final Family64 descriptor scale remains 1.4.

Full-FIT reconstruction of both raw Family64 and its final descriptor block was byte-exact on FIT and TUNE: RMSE and maximum absolute difference were all zero. This confirms that the cross-fitting builder starts from the actual historical prior transformation rather than a replacement approximation.

## Selection and scope of exclusion

Every arm is selected on the same deployment-routed TUNE scorer: original full-FIT inference descriptors, FIT matched-delta values, and a predicted gene shift obtained from `cluster_probability_tune @ cluster_decoder` through the FIT-trained shift ridge at penalty 0.1. Neither observed ctrl19_tune nor observed gene_shift_tune is supplied as a prediction input. The original inference grid is retained: eight top-k values (200, 300, 400, 600, 800, 960, 1200, 1600), five temperature regimes, and ten checkpoint epochs (1, 10, ..., 90).

This is **partial cross-fitting**, conditional on the fixed full-FIT response geometry. The 210-dimensional response basis, SVD64 target projection/whitening, observed donor Response64 coordinates, and coefficient teacher geometry remain frozen. Their supervised FIT construction is not repeated inside folds. The control and gene-shift models also remain frozen and do not enter the retrieval-training input or KL loss. No claim of complete end-to-end fold independence is made.

Thus the isolated question is whether cross-fitting the Family64 regression and scaling improves adapter training, not whether every upstream use of a FIT query's response has been removed. Using query responses to construct the adapter's supervised KL targets is intentional and distinct from using those responses to fit the query's Family64 ridge.

## TUNE results

Canonical is seed 123457. Three-seed means average separately scored models, not an ensemble.

| Arm | Canonical TUNE | Three-seed mean | Population seed std | Selected epochs |
|---|---:|---:|---:|---|
| Historical asymmetric model | 0.33413437008857727 | 0.33368146419525146 | 0.0003614111133683879 | 60, 40, 40 |
| Matched fold-bank control | 0.3339219391345978 | 0.33349740505218506 | 0.00034242828565966653 | 60, 40, 40 |
| Cross-fitted Family64 | 0.33544430136680603 | 0.3349369168281555 | 0.000641967654546698 | 90, 60, 90 |

| Seed | Historical | Fold-bank control | Cross-fitted Family64 |
|---|---:|---:|---:|
| 123457 | 0.33413437008857727 | 0.3339219391345978 | 0.33544430136680603 |
| 123458 | 0.33324986696243286 | 0.3330833613872528 | 0.33533522486686707 |
| 123459 | 0.33366015553474426 | 0.3334869146347046 | 0.33403122425079346 |

Cross-fitting improves all three seeds relative to the matched fold-bank control: paired changes are approximately +0.00152236, +0.00225187, and +0.00054432. The mean paired improvement is +0.001439516. Relative to the exact historical recipe, the mean gain is +0.001255461. Restricting the bank without cross-fitting gives -0.000184055 on average; donor removal alone does not explain the improvement.

The three cross-fitted models select fixed temperature 0.040 with top-k 400, 400, and 600. With the original canonical inference policy (adaptive_moderate, top-k 1200) imposed on every already-selected checkpoint, the mean cross-fitting gain is only +0.000502964 over the matched control and +0.000323555 over the historical arm. This diagnostic does not remove checkpoint selection. It shows that a material portion of the selected-score improvement accompanies a change in inference policy rather than a uniformly better score under the original policy.

Paired bootstrap intervals use 10000 resamples of TUNE perturbations after averaging per-perturbation scores across the three fixed optimization seeds. Cross-fitting minus matched control has a conditional 95% interval [-0.001776787, +0.004549791]. Cross-fitting minus historical has [-0.001905546, +0.004316730]. Both include zero. These intervals are descriptive, conditional on TUNE-selected configurations, not selection-adjusted, not replication across independent fold partitions, and not independent HOLD evidence.

Two cross-fitted models selected the final tested epoch 90. The run does not establish convergence or justify selecting a longer budget using HOLD.

## Post hoc descriptor outlier diagnosis

The initial preparation checks revealed a large fold-4 descriptor difference: query Family64 RMSE versus the original full-FIT descriptor was 36.7700, compared with approximately 0.83-1.33 for the other folds. A read-only diagnostic reconstructed the ridge coefficients and traced individual standardized-prior contributions. It did not alter normalization, retrain models, select another checkpoint, or read HOLD responses.

The outlier is HMGB1 (HGNC:4983). In fold 4, grn_ppr_src column 68 (zero-based, concatenated feature column 9006) has support standard deviation `1.0454218681843486e-06`, just above the legacy source-scaling threshold `1e-6`. Its raw query value is `0.15000465512275696` and support mean is `-2.4568603151919888e-08`. Dividing by that near-zero support standard deviation gives a standardized query value of `143487.234375`.

That feature's normalized Family64 contribution has RMS approximately 620.5824. The HMGB1 descriptor reaches maximum absolute coordinate `1872.7166748046875`. Its rowwise RMS difference from the original full-FIT Family64 is 620.4946 and accounts for approximately 99.9178% of fold 4's squared descriptor difference. The median rowwise difference in that fold is only 0.31895. This squared-difference diagnostic is **not** gene-prediction MSE and does not establish that HMGB1 dominates the training loss or causes the TUNE improvement.

The Family64 output scaling denominators in fold 4 range from approximately 0.002333 to 0.004827, not near the output floor. The large effect is therefore traced to the prior input normalization and the resulting ridge extrapolation, not a vanishing Family64 output standard deviation. The code protects exactly constant or smaller-than-threshold source columns by substituting scale 1.0, but a column marginally above that threshold is divided by its tiny standard deviation. Cross-fitting exposes this instability in the inherited normalization policy.

This is an additional engineering finding, not proof that it caused any earlier HOLD failure. No post hoc normalization repair is included in the reported three-arm scores.

## Verification

The source asymmetric checkpoint's TUNE score and retrained tensor values reproduced exactly. All three paired arms share identical initial tensor hashes for each seed. Full-FIT Family64 reconstruction is exact on FIT and TUNE.

For each fold, adding 10000 to every excluded row of the fixed response-target64 matrix leaves all fitted Family64 predictions and normalized descriptors exactly unchanged. A full-FIT positive control changes its predictions by a maximum of about 2903.77. These poison checks explicitly condition on the already-frozen response coordinate system; they do not certify independence of the earlier basis construction.

The fresh verification process checked 13 input hashes and 42 output hashes, reconstructed all five fold regressions, and replayed all nine selected checkpoints and their fixed-inference score vectors. Per-perturbation scores match within 1e-7. Tiny changes in a displayed float32 mean arise from reduction order, not checkpoint changes. No HOLD response array was decoded and no model was promoted.

Training process elapsed time was 16.7317 seconds. Peak allocated GPU tensor memory was 205964800 bytes; this is not total CUDA process/device residency. Preparation and verification are separate processes and are not included in that training timer.

## Interpretation and next decision

Cross-fitted Family64 gives a small, consistent-in-sign TUNE improvement in this asymmetric-input model. It is not explained by removing donors alone. It does not establish better HOLD performance, solve the earlier adapter-fine-tuning generalization problem, or demonstrate that the full model is now fold-independent.

Before another HOLD evaluation, the next isolated engineering comparison should address the near-constant-prior scaling instability using FIT-only or explicitly label-free prior statistics, with the same bank controls, KL objective, and fold exclusion checks. No particular variance floor, clipping value, or repair benefit has been selected or measured in this study. The existing accepted model remains unchanged.

## Artifacts

Branch: `paper/asymmetric-family64-oof`.

Implementation: `src/rico/experiments/asymmetric_family64_oof.py`.

Training outputs: `/home/machina/rico-controlstate-stopping-experiment/asymmetric_family64_oof/36084977206`.

Training artifact: `10842678779`, `asymmetric-family64-oof-36084977206`, 47 files, 20843270 ZIP bytes. ZIP SHA256: `d5538fff57d31ef89fb55ab153dab1030dd7630585f96a05639599bd4d6ed064`.

Training receipt SHA256: `f1cb237e618a3d0f1b997efdc8c22bfb283ec5d559a3f9ee0eeb282791a870f9`.

Training summary SHA256: `1f8221683ab438f2bb5f1e5fc79b8c5f9c739ddacf5a0e69d5c80f5a5e3f4766`.

Diagnostic outputs: `/home/machina/rico-controlstate-stopping-experiment/asymmetric_family64_oof_diagnostics/36085139446`.

Diagnostic artifact: `10843383262`, `asymmetric-family64-oof-diagnostics-36085139446`, 2 files, 6222 ZIP bytes. ZIP SHA256: `b6b469256e297f5e9c88f68b4e961e91d4f41f7451c57d01ae987b1b2719b0f7`.

Diagnostic JSON SHA256: `361f5bc772f99c8404dafb43c8202c48dc3e7cd391775c87a9cd438b48c8c9f4`.

The training artifact includes the frozen experiment plan, prepared fold descriptors and fixed target64, per-seed selected/final checkpoint states, TUNE score vectors, full inference searches and histories, source/input receipts, and independent verification receipt. Original source artifacts and the accepted model were not overwritten.
