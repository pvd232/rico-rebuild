# Ridge-preserving residual identity with PPI context: completed TUNE and HOLD comparison

## Execution and recovery

Training completed for all 15 models in GitHub Actions run `36088470165`, job `107925486975`, at commit `03fc57364ed9434b8d0d3cec2af5922f0cd72b76`. The self-hosted L4 picked up the previously queued job after the runner was restarted. Training, model selection, and artifact upload succeeded, but the subsequent prediction process failed its TUNE replay assertion before completing prediction freeze or scoring HOLD.

Recovery run `36089252364`, job `107927864776`, at commit `6361b433b6f7856bb3804ec448ff7dc5f359b8b0`, completed prediction, HOLD scoring, independent verification, and artifact upload. It reused every selected checkpoint and inference policy from the training run with **zero optimizer updates and zero new model selections**. The original training artifacts were not overwritten. Values below transcribe the completed `RESIDUAL_TUNE`, `RESIDUAL_FROZEN`, `RESIDUAL_RECOVERY`, `RESIDUAL_HOLD`, `RESIDUAL_SUMMARY`, and verification logs.

The loader defect was feature-block order, not numerical tolerance. Training constructed the modality encoders and concatenation in `gene_family, ppi_spectral, grn_ppr_src, corum` order. Saving the width mapping in JSON with `sort_keys=True` changed its iteration order to `corum, gene_family, grn_ppr_src, ppi_spectral`. Inference rebuilt the source ModuleDict from that JSON order, so named weights loaded successfully but their 32-dimensional outputs were concatenated in the wrong order before the learned fusion layer. This did not affect the ridge bypass but changed learned-residual predictions.

The recovery loader reconstructs the model using the original insertion order preserved in each torch checkpoint's `widths` dictionary, while checking its names and dimensions against the frozen metadata and `base.NAMES`. On the canonical self-residual checkpoint, the maximum per-perturbation TUNE score mismatch was reproduced at `0.25457286834716797` with the original loader and fell to exactly zero with the corrected loader. All 15 saved identity matrices then replayed exactly and all TUNE score vectors replayed within 1e-7. Thus the performance results below use the original trained functions, not the broken reconstruction. The repair does not change the experimental hypothesis or recover performance by retraining.

For the immutable source checkpoints, use `rico.experiments.asymmetric_ridge_residual_replay` at the recovery commit, not the original experiment's uncorrected standalone loader. The source files remain unchanged to preserve their recorded code hashes. The recovery module and its code hashes are explicitly included in the recovery receipts.

## Exact modeling comparison

This is the original asymmetric-input architecture with a single shared HopfieldEncoder(192,384,128):

$$Q_p=[0;0;Z_p],\qquad K_j=[0;R_{64}^{\mathrm{observed}}(j);Z_j].$$

The canonical identity is now optionally

$$Z_i=F_{64}^{\mathrm{ridge}}(i)+W_s h_i+b_s+W_c m_i.$$

Each of the four existing priors receives its own encoder: raw width to 64, GELU, LayerNorm, then 32 and GELU. Their 128 concatenated coordinates pass through a 128-hidden fusion network to 64 coordinates with LayerNorm. The graph message is either zero, a uniform mean of the fused neighbor vectors, or a learned weighted sum of those same vectors. For learned context,

$$a_{ij}=\operatorname{softmax}_{j\in\mathcal N(i)}\left((W_q h_i)^\top(W_k h_j)/\sqrt{32}\right),\qquad m_i=\sum_{j\in\mathcal N(i)}a_{ij}h_j.$$

Weights on nonedges are exactly zero; isolated nodes have zero context. This graph restriction applies to message passing, not to the retrieval donor bank. All FIT donors remain eligible under the original retrieval procedure. Both self and context readouts initialize to zero, so the identity initially equals the cached grouped-ridge identity exactly. No normalization follows the residual addition.

The five arms are: ridge bypass; non-graph self residual; self residual plus mean PPI context; self residual plus learned PPI context; and the latter on one within-split relabeled graph. The mean-versus-learned comparison changes neighbor weighting while retaining the rest of the residual architecture. The learned version adds 4,096 edge-query/key parameters; these are not exactly parameter-matched arms. Trainable parameter counts including the adapter are 272,000, 907,008, 911,104, 915,200, and 915,200, respectively.

The downstream adapter is **randomly initialized with the exact historical seed**, not initialized from a trained accepted checkpoint. Its initial tensors are paired across all five arms, as are the initial residual-identity tensors. This is joint training from a ridge-preserving identity initialization, not residual fine-tuning around a frozen trained adapter.

The baseline ridge descriptors, observed FIT Response64, response coordinates, coefficient-neighborhood teacher targets, FIT matched-delta donor values, and predicted-control gene shifts remain fixed. The one-percent block-RMS standard-deviation floor is used only for FIT-derived normalization of the new residual prior inputs; it does not replace the cached ridge identities. No global PPI score bonus, cross-fitting, reconstruction objective, learned response-value head, or extra loss is included.

The graph is the existing binary PPI union on 2,057 catalog nodes and 92,984 unique undirected edges. The mean degree is 90.407389 and the maximum degree 1,112. Message passing uses external features for all catalog nodes, including unlabeled TUNE/HOLD nodes, but no observed TUNE/HOLD response values. The node universe is not the broader approximately 11,000-node context universe proposed in the design specification. The inherited edge row-order contract remains conditioned on the pinned catalog; this study does not reconstruct raw interaction identifiers.

All arms use the same three seeds (123457, 123458, 123459), 90 full-batch AdamW updates, learning rate 0.0002, weight decay 0.001, fused optimizer, and gradient norm cap 5. The loss remains donor KL at training temperature 0.041 with teacher temperature 0.043. Checkpoints at epochs 1,10,...,90 and the original eight-neighbor-count/five-temperature-regime grid are selected on deployment-routed TUNE. The representation arm is selected by mean TUNE, excluding the shuffled negative control. HOLD scoring is included for every arm and seed after all decisions and predictions are frozen.

## Measured results

Canonical means seed 123457. Means are averages of separately scored models, not ensembles. All HOLD values use the unchanged 273-perturbation, 5,000-gene global-control Pearson-delta scoring surface and predicted-control gene shift at ridge penalty 0.1.

| Configuration | Canonical TUNE | Mean TUNE | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|---:|
| Original ridge identity | 0.33413437008857727 | 0.33368146419525146 | 0.5707383155822754 | 0.5706992745399475 |
| Non-graph self residual | 0.33350032567977905 | 0.33093128601710003 | 0.5662872195243835 | 0.5642536083857218 |
| Residual with mean PPI context | 0.33406874537467957 | 0.3316226303577423 | 0.5651551485061646 | 0.5647594332695007 |
| Residual with learned PPI context | 0.33421313762664795 | 0.33139238754908246 | 0.5651410222053528 | 0.565334677696228 |
| Residual with shuffled learned context | 0.332157701253891 | 0.3304287592569987 | 0.5656586289405823 | 0.5648082693417867 |

The original asymmetric baseline's adapter tensors and TUNE-selected policies reproduce exactly for all three seeds. The canonical HOLD score reproduces exactly at 0.5707383155822754. **Ridge is the mean-TUNE-selected arm and also the best mean-HOLD arm.** Unlike the earlier cross-fitting comparison, this is not a mean-TUNE gain that reverses on HOLD: mean TUNE already rejects every learned-residual alternative.

| Seed | Ridge HOLD | Self residual HOLD | Mean PPI HOLD | Learned PPI HOLD | Shuffled learned HOLD |
|---|---:|---:|---:|---:|---:|
| 123457 | 0.5707383155822754 | 0.5662872195243835 | 0.5651551485061646 | 0.5651410222053528 | 0.5656586289405823 |
| 123458 | 0.5717051029205322 | 0.5634299516677856 | 0.5666221380233765 | 0.5668414235115051 | 0.5651564598083496 |
| 123459 | 0.5696544051170349 | 0.5630436539649963 | 0.5625010132789612 | 0.5640215873718262 | 0.5636097192764282 |

The self-residual arm loses approximately 0.006446 mean HOLD versus ridge. Learned PPI context partially recovers that loss: +0.001081 versus self-only and +0.000575 versus uniform mean context. It remains **0.005365 below ridge**, with loss in all three seeds. Real learned PPI is +0.000526 above its shuffled control on average, but not in every seed. No claim of a reliable learned-weighting advantage is supported by these small graph contrasts.

Selected epochs by arm are ridge [60,40,40], self residual [30,20,30], mean PPI [30,30,20], learned PPI [30,30,30], and shuffled learned [30,20,30]. The learned PPI policies are fixed_040/top-k 300, adaptive_moderate/top-k 200, and fixed_040/top-k 1600 for seeds 123457,123458,123459 respectively.

## Paired contrasts and uncertainty

The bootstrap averages per-perturbation scores across the three fixed optimization seeds and then resamples HOLD perturbations 10,000 times. Intervals are conditional and descriptive, not corrected for previous benchmark reuse or selection history.

| Candidate minus reference | Mean HOLD change | Conditional 95% interval |
|---|---:|---:|
| Self residual minus ridge | -0.006445709 | [-0.009397017, -0.003523978] |
| Mean PPI minus self residual | +0.000505828 | [-0.001762087, +0.002705306] |
| Learned PPI minus self residual | +0.001081075 | [-0.001018549, +0.003066139] |
| Learned PPI minus mean PPI | +0.000575247 | [-0.000828526, +0.001955109] |
| Learned PPI minus shuffled learned | +0.000526411 | [-0.001933262, +0.002892660] |
| Learned PPI minus ridge | -0.005364633 | [-0.008728729, -0.002133422] |

Under the prespecified diagnostic that imposes the original canonical adaptive_moderate/top-k-1200 inference policy on each already-selected checkpoint, learned PPI is still -0.005348 versus ridge. Its advantage over mean context becomes +0.001486. This diagnostic retains TUNE checkpoint selection; it does not isolate all training and inference effects. Both prediction-policy variants were frozen before HOLD scoring.

## Representation and gradient diagnostics

Both readouts were verified to produce exactly zero residual at initialization. During training, nonzero gradients reached the source encoders, fusion module and self readout for every learned arm; graph arms also updated the context readout; learned-weight arms had nonzero gradients in both edge-query and edge-key projections. The result is not explained by accidentally frozen residual or attention parameters.

At selected learned-PPI checkpoints, HOLD residual RMS is approximately 12.46%-13.15% of the ridge identity RMS. HOLD effective ranks are 50.7353,50.7507,50.6666, versus ridge 50.5997 under the reported centered singular-value-entropy definition. These diagnostics do not indicate identity rank collapse, though preserving rank does not guarantee response-prediction quality.

Learned neighbor weights remain broad: average entropy divided by log degree is 0.986387,0.972732,0.983831 across the three seeds, versus 1.0 for uniform averaging. Mean rowwise L1 departures from uniform are 0.240948,0.334612,0.249593. Nonedges retain exactly zero weight. Thus this experiment learns nonuniform weighting, but it has not produced a sparse perturbation-conditioned selector or an AdaPert reconstruction.

## Interpretation

Ridge-preserving initialization prevents a wholesale random-start identity replacement, but it does not guarantee that joint KL training learns a better residual. Under this fixed recipe it does not. The graph additions mitigate some of the non-graph residual loss without approaching ridge. The evidence does not establish the cause: possible optimization co-adaptation, regularization, and supervision choices were not separately tested. In particular, this study does not evaluate a trained-adapter warm start, frozen-adapter residual training, or a residual trust-region penalty.

Do not promote any learned-residual candidate. Preserve the exact asymmetric baseline and the separately accepted three-block baseline. No broader graph universe, new biological modality, additional relation family, or selector was tested here; results should not be generalized to those untested designs. The immediate experimental comparison is closed with HOLD reporting rather than extended after inspecting these scores.

## Verification and saved artifacts

All 15 selected identity matrices replayed exactly after the loader-order repair. All 15 TUNE score vectors replayed within 1e-7 without modifying a checkpoint or policy. Thirty full HOLD prediction matrices (15 selected-policy and 15 fixed-policy diagnostic predictions) were saved and hashed before HOLD truth was opened. Independent verification rebuilt graph and normalizer inputs, reproduced every identity and prediction matrix exactly, and checked all Pearson scores with NumPy float64 within 5e-7 per perturbation. Thirteen pinned input hashes were checked. HOLD remains a repeatedly used developmental benchmark, not an untouched test set.

Branch: `paper/asymmetric-ridge-residual-ppi`.

Training directory: `/home/machina/rico-controlstate-stopping-experiment/asymmetric_ridge_residual_ppi/36088470165`.

Completed recovery directory: `/home/machina/rico-controlstate-stopping-experiment/asymmetric_ridge_residual_replay/36089252364`.

Original training artifact: `10844669593`, 84 files, 155466631 ZIP bytes, SHA256 `a50c2a1afd1d6f3b69595e08a4ea6633662e581f325f46484765581cfe6a6d42`.

Completed artifact: `10844877938`, named `asymmetric-ridge-residual-replay-36089252364`, 121 files, 298526674 ZIP bytes, SHA256 `75fbab720daa38685f919f488b674959987c6b113eeb04fd21bbd1a15b358206`.

Original selection-freeze SHA256: `63923cf5c4ffbc22628d248e214abc61c0e86c9829f2cb202b39bf5748ca6bad`.

Recovery-plan SHA256: `a3344f34f65619f78bc54e3685e065d55af606527c0f53ee43292dbd4860be0d`.

Prediction-manifest SHA256: `af827db83cf345df7260b053283c528823a28bb3290ab908dbef425c59ef1d48`.

Summary SHA256: `8e3051496aab43c984b02e3508dab1bb82f9b763b23f73d6104663f369552037`.

Verification-receipt SHA256: `333788fcec88bbdcaf4639197dd89b9ba3de70c9b00d5d9b26f951cd9692b9f2`.

The completed artifact includes copies of all frozen training artifacts, the unchanged selection manifest, recovered identity/score checks, all predictions, all HOLD scores, inference-policy diagnostics, recovery provenance, and both verification receipts. No production default or accepted model was overwritten, and no model was promoted.
