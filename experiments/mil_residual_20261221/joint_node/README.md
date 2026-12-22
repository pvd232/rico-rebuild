# Does a reconstructed STRING profile improve response prediction?

**Yes for artificially hidden profiles. Keep zero fill for naturally missing profiles.** Training the graph model with explicit link supervision improved masked HOLD response correlation in all three seeds. When we removed the graph messages from the trained joint model, the improvement disappeared. Across the seven genuinely disconnected evaluation genes, the joint model trailed zero fill by 0.00918.

[Paired responses](paired.csv) · [Primary results](summary.json) · [Frozen replays](cross_summary.json) · [Estimator swaps by query](cross_paired.csv) · [Profile geometry](geometry.json) · [Stress tests](stress.json) · [VIPER receipts](receipts/)

## The matched comparison

Each cell is the mean per-query Pearson correlation across 5,000 response genes and three fixed seeds. Higher is better. Queries lose their entire STRING profile. Only the joint model gets an explicit objective to reconstruct the hidden edges.

| Population | Queries | Zero fill | Response only | Joint | Joint minus zero |
|---|---:|---:|---:|---:|---:|
| HOLD, known profiles hidden | 267 | 0.628627 | 0.626403 | **0.632921** | +0.004295 |
| TUNE, known profiles hidden | 80 | 0.656360 | 0.654614 | **0.661718** | +0.005358 |
| HOLD, 1–4 partners, subset of 267 | 32 | 0.420061 | 0.419327 | **0.430747** | +0.010686 |
| HOLD, naturally missing | 5 | 0.277389 | 0.251800 | **0.277625** | +0.000236 |
| TUNE, naturally missing | 2 | **0.762662** | 0.725987 | 0.729953 | −0.032709 |
| HOLD, all | 272 | 0.622170 | 0.619517 | **0.626390** | +0.004220 |
| TUNE, all | 82 | 0.658953 | 0.656354 | **0.663383** | +0.004429 |

The primary contrast on the 267 masked HOLD genes was **+0.006519** against response-only training. The paired query bootstrap interval was +0.003130 to +0.010384. Joint won on 164 genes. Against the stronger zero control the gain was **+0.004295**, with an interval of +0.000908 to +0.008278 and 162 wins.

| Seed | Joint minus response only | Joint minus zero |
|---|---:|---:|
| 123464 | +0.005467 | +0.003765 |
| 123465 | +0.006360 | +0.004154 |
| 123466 | +0.007728 | +0.004964 |

The typical change was smaller. The median gain was +0.000669 against response only and +0.000963 against zero. The five largest gains accounted for 47.6% and 70.3% of the respective net improvements. Removing each comparison's five largest gains left +0.003479 and +0.001301. ZCRB1 had the biggest gain in both. TTC27 had the biggest loss. These exclusions are sensitivity checks selected after scoring.

![TUNE correlation and FIT link loss across the 16 training epochs](training.png)

## Why the original control could win

The [earlier gate](../rtx_fusion/README.md) learned how much to weight existing features. It had no explicit target for a missing profile. The new response-only arm actually predicts the missing profile, and reveals a second way to produce almost identical query features.

The original bug mapped 175 empty STRING rows to the same nonzero vector during standardization. The response-only imputer instead assigned almost uniform probability across the 1,703 candidate partners. The distributions already pointed in nearly the same direction. Normalization preserved that direction and gave every supported profile unit length. The 112-dimensional projection preserved the high similarity.

| Diagnostic on 267 masked HOLD queries | Response only | Joint |
|---|---:|---:|
| Median effective partners, range across seeds | 1,698–1,702 | 56–63 |
| Mean pairwise cosine before projection, range | 0.9970–0.9996 | 0.0840–0.0848 |
| Mean pairwise cosine after projection, range | 0.9959–0.9995 | 0.0781–0.0790 |
| Mean cosine to the true projected profile, range | 0.128–0.136 | 0.703–0.717 |
| Mean average precision | 0.312793 | 0.760741 |
| Precision at four | 0.485643 | 0.838327 |

All 354 evaluation queries had an auxiliary annotation or physical path. On the seven genuinely missing profiles, projected pairwise cosine ranged from 0.993 to 1.000 across response-only seeds and 0.088 to 0.170 across joint seeds. Distinct profiles alone give no guarantee of better response accuracy.

The original [hub audit](../rtx_fusion/audit.json) found that four empty profiles took 876 of 8,228 nearest-neighbor slots. Here we examined the four highest scoring **predicted partners** for each of 267 masked HOLD genes. Joint assigned one of 1,068 slots to an originally empty FIT gene in each seed. Response only assigned 0, 6 and 422 slots across seeds. The almost flat scores let tiny differences drive unstable rankings. These counts use different candidates and a different task from the original neighbor audit.

An independent [stress test](stress.py) removed every pair with a direct physical edge from the ranking candidates and positives at scoring time. Of 11,964 HOLD positives, 6,575 remained across 251 eligible genes. Mean average precision was 0.6955 for joint versus 0.2571 for response only. The model may still exploit indirect paths and shared data sources.

### Are the graph messages doing work?

We held fitted weights fixed and changed the query estimator or its inputs. Each row below uses all 267 artificially masked HOLD genes. The zero column here suppresses the block at inference, whereas the original zero control was trained from scratch.

| Receiving predictor | Own estimator | Other estimator | Own estimator without messages | Zero block |
|---|---:|---:|---:|---:|
| Response only | 0.626403 | 0.629753 | 0.626151 | 0.630374 |
| Joint | 0.632921 | 0.616669 | 0.625364 | 0.626722 |

- **Messages mattered.** Removing them from the joint model cost 0.007557 in correlation, with a paired interval for the change of −0.011132 to −0.004262. Average precision fell to 0.3841. Cyclically shifting the joint fills cost 0.022650. Supplying the observed profile changed correlation by +0.000391, with an interval spanning zero.
- **The estimator and predictor adapted together.** Replacing the joint estimator with the response-only estimator cost 0.016253. Going the other way gained 0.003350, with an interval of −0.000357 to +0.007131. Simply zeroing the response-only block gained 0.003971. Transferring the estimator alone therefore has weaker support.
- **Ranking and response diverged on sparse queries.** For the 32 HOLD genes with one to four partners, disabling messages improved average precision from 0.3536 to 0.4069 while reducing response correlation by 0.01121. Both directions held in all three seeds. The response interval was wide, from −0.02692 to +0.00261.

The gradient probes also show that both losses reached the shared message weights. The weighted reconstruction gradient was 24–28 times the response gradient at epoch 1 and 12–22 times at epoch 16. At epoch 1 the two directions had cosine similarity of at least 0.988. At epoch 8 they opposed one another in all seeds, with cosines from −0.650 to −0.224. The 0.05 coefficient gave reconstruction substantial influence on this layer. The experiment tests a single coefficient.

## Which naturally missing genes benefited?

| Split | Gene | Zero fill | Joint | Change |
|---|---|---:|---:|---:|
| TUNE | TREX2 | 0.708449 | 0.684251 | −0.024198 |
| TUNE | TANGO6 | 0.816875 | 0.775655 | −0.041220 |
| HOLD | ANKRD11 | −0.001064 | −0.005626 | −0.004562 |
| HOLD | DBR1 | 0.273655 | 0.224083 | −0.049572 |
| HOLD | NRBP1 | 0.324574 | 0.336951 | +0.012378 |
| HOLD | CNIH4 | 0.298418 | 0.334140 | +0.035722 |
| HOLD | PGPEP1 | 0.491363 | 0.498575 | +0.007212 |

The correct assignment of joint fills ranked second among all 120 assignments on HOLD and first of two on TUNE. Yet the joint model won only three of seven comparisons against the retrained zero control. The five-gene HOLD change swung from −0.01142 to +0.01187 to +0.00026 by seed. The pooled seven-gene mean was 0.406861 for joint versus 0.416038 for zero.

The most promising alternative in the exploratory replays gave joint fills to the response-only model. It scored 0.287582 on missing HOLD and 0.747644 on missing TUNE. Across seven genes it scored 0.419028, only 0.000279 above zeroing the same predictor's block. The correct assignment can beat almost every swap while still adding very little to abstention.

## Decision after independent review

Keep the corrected availability mask and zero fallback for real isolates. Retain the jointly trained model as a candidate for recovery when known information goes missing. A separate prospective evaluation on fresh naturally missing perturbations should compare joint training, frozen transfer and zero fill. Use response correlation as the decision metric and link ranking as a diagnostic. Only seven of the 175 original isolates have evaluation outcomes here. For context, the [earlier control with observed profiles](../rtx_fusion/README.md) scored 0.630007 on full HOLD. Joint reached 0.626390 with evaluation profiles hidden. The graph, features and information available to the models differed. This comparison leaves the existing default in place.

## Methods

The [locked design](design.json) compares nine new fits. All use the same physical graph, 256 trainable annotation coordinates, a 112-dimensional STRING block, 112 physical coordinates, and the same teacher procedure. The teacher sees zeros throughout its STRING block. Each seed starts with the same predictor core and uses the same minibatch stream across arms. All models train for 16 epochs. We use seeds 123464, 123465 and 123466. The scoring host retains HOLD responses.

We order 2,057 genes by the reference HGNC axis. The [input builder](build.py) checks both interaction axes and separates 1,703 FIT genes from 82 TUNE and 272 HOLD genes. Of the 175 originally empty STRING rows, 168 are in FIT, two in TUNE and five in HOLD. Nine more FIT genes have partners exclusively beyond FIT. Accordingly, the training graph has 1,526 genes with a FIT partner. The 267 covered HOLD genes retain at least one FIT partner as ground truth.

### What the model sees

Every minibatch hides 341 FIT genes, including all response queries. Only the induced 1,362 by 1,362 STRING subgraph supplies visible degrees, messages and donor coordinates. We inject NaNs on both hidden axes on the first batch of each learned arm and verify unchanged predicted logits. At evaluation, all 1,703 FIT genes are available as candidates. The covered evaluation queries lose every STRING edge together. The physical graph and annotations remain available, so the experiment measures recovery with potentially overlapping auxiliary evidence.

The [link model](joint.py) combines candidate degree, annotation cosine and six direct physical measurements with seven propagated messages. Each relation averages visible STRING profiles using its own row-normalized weights. Six relations use physical evidence and the seventh uses the fourth power of annotation cosine. The network combines the pair features and messages in a 32-unit layer followed by a 16-unit layer and one logit per candidate.

Each visible donor contributes its normalized weighted STRING row. Each inferred query contributes its normalized softmax distribution over the same candidates. Both map through the same fixed Gaussian codes of width 112. This avoids learning a projection from hidden STRING entries. Rows lacking auxiliary support stay zero. The imputed block feeds both the query encoder and retrieval. The response model learns one shared scale for the concatenated STRING and physical coordinates.

- **Zero** uses visible donor profiles and sets hidden query coordinates to zero.
- **Response** trains the imputer through the existing response model objectives. The link loss has zero weight.
- **Joint** adds 0.05 times the cross-entropy to a uniform distribution over each hidden gene's positive visible partners. Rows without a positive partner contribute zero and stay outside that loss denominator.

The [training adapter](apply.py) leaves the original response objectives in place. On the first minibatch of epochs 1, 2, 8 and 16 it separately differentiates the sum of gene correlation and coefficient losses and the unweighted link loss with respect to the seven-channel message weight matrix. Ratios include the 0.05 weight. These probes precede gradient clipping and AdamW. They exclude other losses and describe a single layer.

### How we score

For each perturbation, the [scorer](score.py) calculates Pearson correlation of predicted and measured changes across 5,000 genes after the fixed residual reliability adjustment. The primary contrast is joint minus response on covered HOLD queries, averaging across seeds and then queries. The zero control answers whether the entire learned imputation procedure helped. Descriptive 95% intervals resample paired queries 20,000 times with seed 1221 after averaging over the three fits. These intervals condition on the fitted models. Genes can be dependent, both splits informed earlier work and the intervals omit selection and multiplicity corrections.

For partner ranking, average precision groups tied scores. Precision at four splits credit across a tied boundary. Each covered query carries equal weight. The [geometry audit](geometry.py) measures effective partner count as the reciprocal of the sum of squared softmax probabilities. Its top-four counts describe predicted partners. The student consumes a dense distribution. The [original hub audit](../rtx_fusion/audit.json) counted nearest neighbors under a different retrieval rule.

The [crossover](cross.json) holds each recipient checkpoint fixed and replaces only the learned link scorer with its counterpart from the same seed. Each recipient has the same FIT bank and code matrix across replays. A second pass zeros the 32 × 7 message weight matrix and retains direct features. The [crossover scorer](cross_score.py) checks the original cold predictions and the exchanged logits against the archived models. These interventions test reliance at inference. A model trained from scratch without messages could behave differently.

The other frozen replays zero the query block, insert observed profiles where available, or cyclically shift fills across the entire split. A separate assignment test evaluates all permutations of the naturally missing profiles within each split, using the same permutation for every seed. These ranks describe the observed assignments. Observed profiles enter an encoder trained on masked queries and give a sensitivity check rather than a performance ceiling.

## Inputs and provenance

Run ID: 01MADJJ5FPZRS3W4FXNJ4PTAA8

One Spot RTX PRO 6000 Blackwell in Taiwan ran all nine fits and six frozen replays. We used an isolated copy of vp with Hyperdisk Balanced for G4. The installed CLI and production model remain unchanged. The release command confirmed deletion of this worker and its boot disk.

| VIPER stage | Output | Verified producing run |
|---|---|---|
| joint_spot_1221 | Training source archive, contract and launch | [01MADGM02JWWFR0M80P4ATHRCB](receipts/joint_spot_1221.receipt) |
| cross_spot_1221 | Diagnostic replay source archive, contract and launch | [01MADGVJ7T74C61DCWBCYFGD2C](receipts/cross_spot_1221.receipt) |
| benchmark_joint_1221 | summary.json, paired.csv and benchmark.json | [01MADJJ5FPZRS3W4FXNJ4PTAA8](receipts/benchmark_joint_1221.receipt) |
| scores_joint_1221 | Checkpoint pointers, predictions from frozen replays, diagnostic tables, logs and validation reports | [01MADJTJH8XG57Z5GE2C7TNJ1T](receipts/scores_joint_1221.receipt) |

[Training dispatch](https://github.com/pvd232/rico-rebuild/blob/455df0c9c5cabf0c8f0cfd4de306fe9402ff5af4/controller.py) and [replay dispatch](https://github.com/pvd232/rico-rebuild/blob/09b1ad7b86f268a88c35bb45eac7a71e12f08fe9/controller.py) seal the files and start checked jobs on the worker. The [benchmark](https://github.com/pvd232/rico-rebuild/blob/a3f12282717b37d3e60e976d8c426ad872b9d59b/benchmark.py) validates dispatch provenance and executes the paired scorer on authenticated prediction archives. The [evidence manifest](evidence.json) records the separate exploratory diagnostics. The archive contains the checkpoint object names, generations and hashes. Each checkpoint was read back from that generation and verified before release.

The [input manifest](inputs.json) records the digests for every metrics archive and training log, both target files, raw STRING matrix, availability vector, physical sources, priors, code matrix, training materials and runtime. [Full fit provenance](summary.json) includes seed-specific initialization and data streams, prior and response basis digests, model and teacher hashes, and all gradient probes. Only the FIT by FIT slice in train.pt enters STRING training. The query edge file supplies the observed-profile intervention and identifies the seven isolates during replay. Response labels for HOLD stayed on the scoring host.

Use the [exact training revision](https://github.com/pvd232/rico-rebuild/tree/32b07f23d649b11a76be57d17a49b3678f2c9556/experiments/mil_residual_20261221/joint_node) for byte-level reproduction. The current version adds a student type declaration and import formatting. The [frozen replay revision](https://github.com/pvd232/rico-rebuild/tree/321414fa4182ae5f95cbfcd1b2d5536d004cedfb/experiments/mil_residual_20261221/joint_node) records the diagnostic interventions. The launch scripts bind to the original worker, SSH socket and pinned runtime.

## Evidence and verification scope

Independent checks recomputed Pearson correlations and partner rankings from the archived predictions, confirmed the common teacher digest within each seed and verified all 354 query support flags. An independent invocation of the paired scorer reproduced the VIPER summary and 1,062-row table byte for byte. The checks establish reproducibility on these archived inputs. They leave external validity on naturally missing genes open.

Ruff and Pyrefly passed on the experiment directory. The full scans across 402 tracked Python files failed with exit code 1 for each tool and scope. Ruff reported 1 active and 629 archived findings. Pyrefly reported 125 active and 621 archived findings. The normalized findings matched the previous checkout exactly. The evidence archive includes full reports, file lists and intermediate scans.
