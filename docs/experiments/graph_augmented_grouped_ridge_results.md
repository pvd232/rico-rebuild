# Graph-augmented grouped ridge: completed TUNE and HOLD comparison

## Execution

GitHub Actions run `36090343589`, job `107931238998`, completed successfully on the self-hosted L4 at commit `c1d88e48c68bdfbe969fccb9dc877c37a4b05198`. Preparation, training, prediction freeze, HOLD scoring, independent replay, and artifact upload all succeeded without a recovery run. This report transcribes the completed GRAPH_RIDGE_PLAN, GRAPH_RIDGE_REWIRED, GRAPH_RIDGE_FEATURES, GRAPH_RIDGE_TUNE, GRAPH_RIDGE_FROZEN, GRAPH_RIDGE_HOLD, GRAPH_RIDGE_SUMMARY, and GRAPH_RIDGE_VERIFIED logs.

The domain module is `src/rico/domain/graph_context_ridge.py`; the experiment is `src/rico/experiments/graph_augmented_grouped_ridge.py`; the workflow is `.github/workflows/graph-augmented-grouped-ridge.yml`. This is the agreed graph-feature augmentation diagnostic, not an implementation of the specification's end-to-end AlphaGenome graph encoder.

## Exact intervention

The four original self-prior blocks remain gene_family, ppi_spectral, grn_ppr_src, and corum in that explicit order. The self features retain their original FIT-only means and standard deviations, including the historical rule replacing standard deviations at or below 1e-6 with 1. No PCA, new modality, neural identity encoder, output-response graph refinement, or new node universe is introduced.

For each prior, a second feature block is the raw external-prior average over the gene's direct neighbors in the existing binary PPI graph. Isolated rows receive zero raw context. The added blocks use their own FIT-only normalization with the already established 1% block-RMS standard-deviation floor (absolute minimum 1e-6); this does not change self-feature preprocessing. Centering a zero raw isolated-node context can yield a nonzero standardized vector, as expected for a centered feature.

Grouped ridge jointly fits self and context features to the same frozen FIT-only, whitened 64-dimensional response-SVD targets. The target64 array is reused from the verified run 36084977206; the SVD is not recomputed. The unpenalized intercept and output normalization to the original Family64 scale are retained.

The self-prior penalties are 100000 times [1, 0.125, 1, 1]. Each context prior receives rho times its corresponding self-prior penalty. The prespecified rho grid is 0.25, 1, 4, 16, 64. Larger rho means more shrinkage of context coefficients, not a stronger graph contribution. There is an explicit context-off path using the exact cached baseline, plus an independently reconstructed context-off ridge control to measure numerical reconstruction differences.

Every identity is consumed by the original asymmetric shared HopfieldEncoder(192,384,128): Q=[0,0,Family64], K=[0,observed FIT Response64,Family64]. The full FIT donor bank, observed donor responses, coefficient-neighborhood teacher, donor-KL objective, and FIT-trained predicted-control gene-shift path at penalty 0.1 remain unchanged. The adapter is trained with identical seed-paired initial weights, 90 full-batch AdamW updates, learning rate 0.0002, weight decay 0.001, fused optimizer, gradient cap 5, and the original checkpoint/top-k/temperature selection grid. Identity is precomputed rather than jointly updated during adapter training.

The exported Family64 remains a canonical Perturbation Identity artifact separate from the Hopfield adapter. This preserves the shared-representation boundary; Student MIL was not evaluated here.

## Graph control

The graph remains the existing 2057-node catalog with 92984 unique undirected binary edges. External features for all nodes, including unlabeled TUNE/HOLD nodes, may enter neighbor averages; treated query responses do not. The inherited edge-to-catalog row-order contract is pinned rather than reconstructed from raw interaction identifiers in this experiment.

The null uses seed 81173 and five accepted double-edge swaps per edge, separately within each undirected FIT/TUNE/HOLD split-pair block. It preserves every named node's degree, and more strictly, its number of neighbors in each split. It preserves edge counts, simplicity, symmetry and isolated nodes. It is not a node-label shuffle. The 464920 accepted swaps retained 22.770584% of original edges. This is one finite rewiring chain, not proof of uniform null sampling or replication over independent null graphs.

## Complete aggregate results

Canonical is seed 123457. Three-seed means average separately scored models, not ensemble predictions. All HOLD scores use the same 273 perturbations, 5000 genes, and global-control Pearson-delta surface. Every checkpoint and inference setting was selected using deployment-routed TUNE before HOLD scoring.

| Identity / context | Penalty multiplier rho | Canonical TUNE | Mean TUNE | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|---:|---:|
| Original cached ridge | off | 0.334134370 | 0.333681464 | 0.570738316 | 0.570699275 |
| Independently reconstructed ridge | off | 0.334134668 | 0.333681504 | 0.570738316 | 0.570699314 |
| Real PPI | 0.25 | 0.317897439 | 0.317677995 | 0.543591082 | 0.545145611 |
| Real PPI | 1 | 0.325819939 | 0.324929217 | 0.557094932 | 0.557855944 |
| Real PPI | 4 | 0.333945423 | 0.333343565 | 0.566953540 | 0.566675941 |
| **Real PPI, TUNE-selected** | **16** | **0.336267173** | **0.335815171** | **0.570145249** | **0.569633444** |
| Real PPI | 64 | 0.335187316 | 0.334640543 | 0.570813596 | 0.570801218 |
| Rewired PPI | 0.25 | 0.279558897 | 0.279731154 | 0.494512439 | 0.491414110 |
| Rewired PPI | 1 | 0.306693882 | 0.307103594 | 0.540868402 | 0.541297833 |
| Rewired PPI | 4 | 0.327129960 | 0.325831503 | 0.562197745 | 0.563071946 |
| Rewired PPI | 16 | 0.332768977 | 0.332162430 | 0.569385588 | 0.569730481 |
| Rewired PPI | 64 | 0.333997846 | 0.333514988 | 0.570505202 | 0.570554753 |

The real-PPI family selects rho=16 on mean TUNE, even when context-off is available. The rewired family selects context-off; among positive context settings only, it selects rho=64. The context-off reconstruction's FIT descriptors and all three selected adapter tensors are exactly the historical ones. TUNE/HOLD descriptors differ only at RMSE approximately 5.39e-7 and 6.30e-7, respectively; the mean HOLD difference is approximately 4e-8 when subtracting the float32 aggregate means. The canonical baseline exactly reproduces 0.5707383155822754.

## Seed results

| Configuration | Seed 123457 HOLD | Seed 123458 HOLD | Seed 123459 HOLD |
|---|---:|---:|---:|
| Original | 0.5707383155822754 | 0.5717051029205322 | 0.5696544051170349 |
| Refit off | 0.5707383155822754 | 0.5717053413391113 | 0.5696542859077454 |
| Real rho=0.25 | 0.5435910820960999 | 0.5448213219642639 | 0.5470244288444519 |
| Real rho=1 | 0.557094931602478 | 0.5599488615989685 | 0.5565240383148193 |
| Real rho=4 | 0.5669535398483276 | 0.5668189525604248 | 0.5662553310394287 |
| Real rho=16 | 0.5701452493667603 | 0.5699912309646606 | 0.5687638521194458 |
| Real rho=64 | 0.5708135962486267 | 0.5717405080795288 | 0.5698495507240295 |
| Rewired rho=0.25 | 0.4945124387741089 | 0.4877973794937134 | 0.4919325113296509 |
| Rewired rho=1 | 0.5408684015274048 | 0.5416069030761719 | 0.541418194770813 |
| Rewired rho=4 | 0.562197744846344 | 0.5638328790664673 | 0.5631852149963379 |
| Rewired rho=16 | 0.5693855881690979 | 0.5709879398345947 | 0.5688179135322571 |
| Rewired rho=64 | 0.5705052018165588 | 0.5716618895530701 | 0.5694971680641174 |

At the selected real-PPI rho=16, epochs are [50,40,60]; all three use fixed temperature 0.040 and top-k 1600 capped to the 1427 FIT donors. Its HOLD decreases in all three seeds. The selected recipe improves mean TUNE by approximately 0.002134 but decreases mean HOLD by approximately 0.001066; canonical HOLD decreases by approximately 0.000593.

At rho=64, mean HOLD is approximately 0.000102 above the original, with small positive changes in all three seeds. This was not the TUNE-selected penalty. It is reported descriptively, not substituted for the selected result or promoted after looking at HOLD.

## Paired uncertainty and interpretation

The bootstrap averages each perturbation's score across the three fixed optimization seeds and resamples 273 HOLD perturbations 10000 times. It does not account for repeated benchmark use, model/penalty selection history, alternative splits, or independent graph-rewiring realizations.

| Contrast | Mean HOLD change | Conditional 95% interval |
|---|---:|---:|
| Real rho=16 minus original | -0.001065856 | [-0.004922439, +0.002573114] |
| Real rho=16 minus rewired rho=16 | -0.000097013 | [-0.004042427, +0.003696786] |
| Real rho=64 minus original | +0.000101925 | [-0.001359782, +0.001587196] |
| Real rho=64 minus rewired rho=64 | +0.000246489 | [-0.001081876, +0.001662785] |
| Real rho=0.25 minus original | -0.025553701 | [-0.036211567, -0.015097916] |
| Real rho=0.25 minus rewired rho=0.25 | +0.053731459 | [+0.037796208, +0.070268292] |
| Real rho=1 minus original | -0.012843360 | [-0.021707760, -0.004247180] |
| Real rho=1 minus rewired rho=1 | +0.016558111 | [+0.004577004, +0.028549652] |
| Real rho=4 minus original | -0.004023367 | [-0.010616879, +0.002484044] |
| Real rho=4 minus rewired rho=4 | +0.003603988 | [-0.004388359, +0.011659013] |

The result does not support promotion. Real graph context is less damaging than rewired context under weak shrinkage, but being better than a strongly degraded null is not evidence of useful incremental prediction over the original ridge. At the TUNE-selected strength, real and rewired context have essentially the same mean HOLD. Increasing context shrinkage brings performance back toward the original model; the strongest tested shrinkage has a negligible positive HOLD difference with an interval spanning zero.

This experiment removes the jointly trained nonlinear identity from the comparison, but it still does not establish which source feature, graph universe, regularization choice, or response component limits generalization. It does not refute all uses of PPI or all graph encoders. The broader graph-context universe was not tested. If proceeding to the previously proposed next structural comparison, keep the estimator and existing feature families fixed and compare the current perturbation-only graph with a feature-covered expanded neighborhood; do not claim that a nominal 11000-node universe already exists or that missing feature coverage can be filled silently.

## Verification and artifacts

Every checkpoint, identity and TUNE choice was frozen before HOLD truth was decoded. All 36 HOLD prediction matrices were saved and hashed before scoring. A fresh process rebuilt all 11 non-cached grouped-ridge fits, reconstructed the real graph and the exact rewiring chain, rebuilt both context normalizers, and reproduced all identity and prediction matrices exactly. It replayed all 36 TUNE score vectors within 1e-7. HOLD scores were independently recomputed with NumPy float64 and checked to 5e-7 per perturbation. Thirteen base input hashes, the source target64 artifact and graph checksum were checked. No optimizer update or model choice occurred after freeze. No accepted artifact or production default was overwritten.

Branch: `paper/graph-augmented-grouped-ridge`.

Runner output: `/home/machina/rico-controlstate-stopping-experiment/graph_augmented_grouped_ridge/36090343589`.

Actions artifact: `10846040350`, named `graph-augmented-grouped-ridge-36090343589`, 212 files, 243313799 ZIP bytes.

Artifact ZIP SHA256: `000f0e5d2668f6bf427b22d2c82859795e151ee828687ec06536d2c0389fa0b1`.

Freeze SHA256: `8ce82fb4b53daa252b900ea8cbcd0643d7030bd361958aa353a56dad6b794069`.

Prediction manifest SHA256: `5950b38ddf4c5d1e7a6454dde130e180f042d0189bba7a1b9b315d3eccb66e2f`.

Summary SHA256: `6ca9fccdffb8c0106338da0ea9766e83c44d9005a6568a9cc20cb7adaaa94ce6`.

The artifact contains all 12 identity configurations, all 36 selected checkpoints, complete TUNE searches, graph and null, normalizers, target64, all predictions and score vectors, a generated report, input/code/selection manifests, execution logs and the verification receipt. No model was promoted.
