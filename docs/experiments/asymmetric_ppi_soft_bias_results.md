# Asymmetric Hopfield with soft PPI retrieval bias: TUNE and HOLD results

## Execution and reporting protocol

GitHub Actions run `36087244204`, job `107921763229`, completed successfully on the self-hosted L4 at commit `374d5d93c315b590dd8f3e6f8de13d8e5adee531`. The implementation is `src/rico/experiments/asymmetric_ppi_soft_bias.py`; the workflow is `.github/workflows/asymmetric-ppi-soft-bias.yml`. Graph input schema was resolved in run `36087052632` before the modeling run.

The workflow includes training, TUNE selection, prediction freezing, HOLD scoring, independent verification, and artifact upload. HOLD reporting is part of the completed experiment rather than a separately approved follow-up. All prespecified bias strengths are reported below, not only the selected strength. Model choices remain TUNE-based. HOLD has been used in prior project development and is not an untouched test set.

All numbers below are measured from the completed `PPI_BIAS_TUNE`, `PPI_BIAS_FROZEN`, `PPI_BIAS_HOLD`, `PPI_BIAS_SUMMARY`, and `PPI_BIAS_VERIFIED` logs.

## Exact intervention

This tests the original **asymmetric-input, shared-encoder** model, not separate query/key networks and not the failed cross-fitted Family64 model:

$$Q_p=[0;0;F_{64}(p)],\qquad K_j=[0;R_{64}^{\mathrm{observed}}(j);F_{64}(j)].$$

Grouped-ridge Family64, observed FIT Response64 keys, FIT matched-delta values, the full FIT donor bank, coefficient-neighborhood teacher targets, and predicted-control gene shift remain unchanged. The encoder remains HopfieldEncoder(192,384,128). There is no new query Response64 predictor, graph neural network, learned value head, biological candidate mask, or reconstruction loss.

The only new modeling term is the fixed positive edge bonus:

$$s_{pj}=E_\theta(Q_p)^\top E_\theta(K_j)+\lambda A^{\mathrm{PPI}}_{pj}.$$

Here A is the existing binary undirected PPI-union adjacency restricted to query-to-FIT donor pairs. This follows the binary-edge soft-bias construction used in the earlier `end_to_end_bio_identity_v1.py` experiment; it is not the PPI-spectral cosine graph and is not the four-prior cosine-bias mixture in `e2e_bio_identity_clean.py`.

During training, s is divided by 0.041 and optimized with the original donor-KL objective. Teacher temperature remains 0.043, teacher top-k is 1600 capped to available non-self FIT donors, and each query's own donor is masked. During inference the original top-k and temperature routines operate on s. Thus, in adaptive regimes, the added bonus can also influence the inferred temperature through the maximum similarity, just as in the earlier soft-bias implementation. The study measures that complete operator, not a temperature-decoupled edge effect.

The same 90 full-batch AdamW updates, learning rate 0.0002, weight decay 0.001, fused optimizer, and gradient norm cap 5 are used for every model. Seeds are 123457, 123458, and 123459; initial encoder tensors are paired exactly across arms for each seed. Checkpoints are evaluated at epochs 1,10,...,90, using the unchanged eight-top-k/five-temperature-regime TUNE grid.

The prespecified lambda grid is 0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08. Checkpoints and inference settings are selected separately on TUNE, and the common lambda is selected by the three-seed mean TUNE score. After that selection, one graph-label-permuted control is trained at the selected positive lambda with the same budget and TUNE checkpoint/inference search. No additional lambda is selected for that control.

The original no-bias models reproduced all three previously selected encoder tensors and TUNE policies exactly. The canonical HOLD baseline also reproduced exactly at 0.5707383155822754.

## Graph and negative-control scope

The edge artifact is `/home/machina/rico/experiments/interaction_family/runs/canonical/01M2VYJ0XRZX3AST61RT9VY7ZX/artifacts/build_ppi_union/edges/interactions/ppi_union/edges.npz`, SHA256 `d2f352822a582052594440b251a3a92ae7c85f0c6a7207047ce394c755a1cd12`.

There are 2057 catalog nodes and 92984 unique undirected retained edges. Of 1043453 raw edge records, 199843 have valid distinct endpoints within this catalog before duplicate collapse. The remaining 843610 records are excluded by the inherited endpoint/self-loop rule. These are raw-record counts, not an estimate of lost biological information or proof of an ingestion defect. The graph is kept sparse before materializing only query-to-FIT pair matrices.

The edge archive has no independent nonempty HGNC axis. Its row_a/row_b fields inherit the existing canonical GeneCatalog row-order contract, whose file hash is pinned. This experiment does not independently re-resolve every raw interaction identifier.

Mean PPI-linked FIT donors per query are 58.068676 on FIT, 56.221287 on TUNE, and 78.219780 on HOLD. Fractions with at least one PPI donor are 0.965662, 0.971989, and 0.996337 respectively. Nonedges remain eligible for retrieval; only the original retrieval top-k restricts the final weighted bank.

The negative control relabels graph nodes within each of FIT/TUNE/HOLD using fixed seed 81173. It preserves graph structure up to relabeling, split-pair edge counts, and degree multisets within each split, but not each named gene's original degree or biological relationships. Only one graph permutation was tested, repeated across the three encoder seeds.

## Main results

Canonical is seed 123457. Means average three separately scored models, not an ensemble. Every row's checkpoint and inference settings were selected using TUNE before any HOLD score was computed.

| PPI bias lambda | Canonical TUNE | Mean TUNE | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|---:|
| 0, original asymmetric | 0.33413437008857727 | 0.33368146419525146 | 0.5707383155822754 | 0.5706992745399475 |
| 0.0025 | 0.3342013657093048 | 0.3337549567222595 | 0.5708973407745361 | 0.5708050926526388 |
| 0.005 | 0.33426937460899353 | 0.3338254491488139 | 0.5710458159446716 | 0.5709165732065836 |
| 0.01 | 0.33439168334007263 | 0.3339570462703705 | 0.5713016390800476 | 0.5710853139559428 |
| 0.02 | 0.3345797657966614 | 0.33415962258974713 | 0.5717036724090576 | 0.5713453888893127 |
| 0.04 | 0.3347380459308624 | 0.3344389994939168 | 0.571251392364502 | 0.5713323752085367 |
| **0.08, selected on mean TUNE** | **0.3349562883377075** | **0.33475178480148315** | **0.5710718631744385** | **0.5710153579711914** |
| Shuffled PPI, lambda 0.08 | 0.33334237337112427 | 0.3330562214056651 | 0.568999707698822 | 0.5688275893529257 |

The TUNE-selected lambda 0.08 improves canonical HOLD by approximately +0.000334 and mean HOLD by +0.000316 versus the original asymmetric model. Its paired per-seed HOLD changes are approximately +0.000334, -0.000314, and +0.000929. Improvement is not positive in every seed.

Mean TUNE rises monotonically over this grid, selecting its upper endpoint. Mean HOLD peaks descriptively at lambda 0.02 (0.571345), with 0.04 very close (0.571332), then declines at 0.08 (0.571015). These alternate HOLD values are reported transparently, not used to replace the TUNE-selected configuration. No post-HOLD strength sweep or checkpoint change was performed.

At lambda 0.08, real PPI is higher than the shuffled control by approximately +0.002188 mean HOLD, with positive paired differences in all three encoder seeds. The shuffled control is itself below the no-bias baseline. This supports the relevance of graph-label correspondence in this tested setup; it is not proof of a general population effect or an independent replication over graph permutations.

## Selected configuration and uncertainty

At the TUNE-selected lambda 0.08, all three checkpoints select epoch 40, fixed temperature 0.040, and top-k 400,600,600 respectively. Their HOLD scores are 0.5710718631744385, 0.5713909864425659, and 0.5705832242965698.

The paired conditional 95% bootstrap interval for selected PPI minus no bias is [-0.0029430373, +0.0036810771]. For real PPI minus shuffled PPI it is [-0.0015366082, +0.0059969288]. Bootstrap resampling uses 10000 HOLD-perturbation resamples after averaging each perturbation's score across the three fixed encoder seeds. Both intervals include zero. They do not account for repeated benchmark use, model-selection history, or variability over independent graph permutations.

A prespecified inference-policy diagnostic imposes the original canonical adaptive_moderate/top-k-1200 policy on every already-selected checkpoint. Under that policy, the mean HOLD gain for lambda 0.08 over no bias is +0.000708917. This diagnostic still conditions on TUNE-selected checkpoints; it does not isolate training, direct reweighting, and adaptive-temperature effects individually. Both policy versions were frozen before HOLD scoring.

## Verification

The no-bias baseline's selected tensors and TUNE policies reproduced exactly for all three seeds. The canonical HOLD baseline was exactly 0.5707383155822754, with no baseline shift.

All 24 models and policies were frozen before HOLD truth. Forty-eight full HOLD prediction matrices were saved and hashed: 24 under their selected inference policies and 24 under the prespecified fixed-policy diagnostic. Every model uses the same deployment-faithful predicted gene-shift path, with predicted HOLD/TUNE control state and FIT-trained shift ridge at penalty 0.1. Observed query response-state blocks are not supplied to either query input.

A fresh verification process checked 13 input hashes, code and graph hashes, rebuilt real and permuted graph pair matrices, replayed TUNE scores within 1e-7, and reproduced all 48 HOLD prediction matrices exactly. HOLD scores were independently recomputed in NumPy float64 and agreed within 5e-7 per perturbation. No optimizer updates or new selections occurred in HOLD scoring or verification.

No accepted checkpoint, prior, or production default was overwritten, and no candidate was promoted. The separate accepted three-block model's previously verified canonical HOLD is 0.5728094577789307 and mean is 0.5737000107765198; these reference values were not rescored in this run.

## Interpretation

The fixed PPI edge bonus produces a small measured improvement on this asymmetric model, unlike the negative cross-fitting result. It also performs better than the one tested relabeled graph. The gain over the original model is small and uncertain, and it does not displace the accepted three-block model.

The result narrows the claim: biological donor bias can help without replacing grouped-ridge identity, but a single global binary-edge bonus is not a demonstrated route to a material accuracy gain. Increasing lambda beyond the tested range is not justified by these HOLD scores; doing so would be another explicitly developmental, TUNE-selected experiment. The next planned representation comparison remains ridge-initialized residual identity learning without versus with learned biological-neighbor weighting, rather than another wholesale random-start identity replacement.

## Artifacts

Branch: `paper/asymmetric-ppi-soft-bias`.

Runner output: `/home/machina/rico-controlstate-stopping-experiment/asymmetric_ppi_soft_bias/36087244204`.

Actions artifact: `10843664562`, named `asymmetric-ppi-soft-bias-36087244204`, 157 files, 299450049 ZIP bytes.

Artifact SHA256: `7bbd607d207d3edada6682266e3e973f3fd1864013213498b39fa44212f6cd69`.

Freeze SHA256: `ce6f9a0c7ae78b61a4e65b74c5d6573bda20b85554e58aa869843d34a53b36df`.

Prediction manifest SHA256: `88c35900a50641952f4c9371d7b9ecc89ec71bfc6977ee774b6b72fb68cf6a38`.

Summary SHA256: `a44b374e45b8fd7491ea4b513a76fc792f6a841185bd8e7375d2c8e2075bb416`.

The artifact includes the plan, graph pair matrices and null permutation hashes, unchanged HOLD inference inputs, selected/final model checkpoints, training histories, complete TUNE searches, selected/fixed-policy HOLD predictions, TUNE/HOLD score vectors, aggregate results, logs, and independent verification receipt.
