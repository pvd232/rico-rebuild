# Recovering missing STRING profiles

**Mask empty rows before selecting neighbors. Keep the existing dual student for response prediction.** A graph model recovered hidden STRING partners much better than direct features alone. Feeding its predictions back into the response model helped four of five missing HOLD genes, but the simpler fill matched its mean. Both missing TUNE genes lost accuracy. The evidence supports link recovery and leaves the downstream benefit open.

[Graph audit](audit.json) · [Link recovery](recovery.json) · [Seven missing queries](probe.json) · [Paired response scores](summary.json) · [All query scores](paired.csv) · [Gate diagnostics](gain-report.json) · [VIPER receipts](receipts/)

## What did the graph learn?

We hid complete nodes in five folds of the 1,703 FIT genes. Each fold excludes the query genes from both axes of the STRING graph before computing any message or degree. Four inner folds repeat that exclusion during training. We align both matrix axes by HGNC ID. The experiment uses raw positive STRING entries and excludes response measurements, TUNE and HOLD.

Of 1,703 FIT genes, 177 have zero FIT partners, including nine linked exclusively outside FIT. Another 17 lost every partner to the same fold. The remaining 1,509 have a positive candidate and contribute to average precision. This estimates performance under artificial deletion. The true links of the 175 original empty profiles remain unknown.

| Model | Mean average precision | Precision at 4 | Recall at 4 |
|---|---:|---:|---:|
| Visible partner degree | 0.1025 | 0.1214 | 0.0097 |
| Annotation cosine | 0.4391 | 0.6057 | 0.1874 |
| Six physical sources | 0.3134 | 0.5605 | 0.1818 |
| Fixed diffusion | 0.5435 | 0.6279 | 0.1530 |
| Direct pair MLP | 0.5515 | 0.6955 | 0.2393 |
| **One-hop graph model** | **0.7060** | **0.7646** | **0.2635** |
| Same graph model with messages removed at inference | 0.4944 | 0.6895 | 0.2361 |

The direct MLP sees target degree in the visible graph, annotation cosine and six physical measurements for each pair. The [graph model](recover.py) also aggregates visible STRING profiles through seven separately normalized relations. Six follow physical edges and one follows annotation similarity. A learned linear map mixes the seven messages before the shared nonlinear scoring layers. Both models optimize a listwise loss over all visible candidates with the same 160 updates and three seeds per fold. The GNN wins on 1,272 of 1,509 queries by seed-averaged average precision. The estimated gain is +0.1545, with a descriptive paired query bootstrap interval of +0.1462 to +0.1627. Graph-connected queries can be dependent. The interval conditions on the folds and trained networks.

Two checks qualify that result.

- After excluding candidate pairs with any direct physical edge from both positives and negatives, 1,384 genes remain eligible. Average precision is 0.6002 with messages and 0.3284 for the direct MLP. The sources can share indirect evidence.
- For the 297 genes with only one to four visible positives, average precision is 0.4640 against 0.4193. The gain is smaller here than on well-connected genes. Precision at four is 0.2882, so assigning four hard links to every missing gene would overstate confidence.

We group tied scores at each threshold for average precision and share credit uniformly at the top-four boundary. [Independent checks](metric-checks.json) compared these calculations with scikit-learn and enumerated tie orders. [Paired contrasts](contrast.json) use 20,000 bootstrap draws with seed 1221.

## Does imputation improve the actual response?

This exploratory replay changes only the direct STRING query coordinates of the seven missing evaluation genes. It uses the three frozen dual checkpoints. The donor bank, original graph, teacher and all trained weights stay fixed. Both fills average 15 models across seeds and folds. Each predicts a partner distribution over 1,526 connected FIT genes. We find the four most similar observed FIT profiles, average their existing 112-dimensional STRING vectors using cosine weights, then shrink by the largest cosine. This final projection is a heuristic. It has a different objective from edge ranking. Three of the 175 missing profiles lacked usable auxiliary similarity and stayed zero. All seven evaluation profiles received a fill.

| Split | Gene | Original zero | MLP fill | GNN fill | GNN change |
|---|---|---:|---:|---:|---:|
| TUNE | TREX2 | 0.72154 | 0.72237 | 0.71322 | −0.00832 |
| TUNE | TANGO6 | 0.78191 | 0.70779 | 0.76308 | −0.01883 |
| HOLD | ANKRD11 | 0.00437 | 0.02044 | 0.01240 | +0.00803 |
| HOLD | DBR1 | 0.27730 | 0.26972 | 0.26897 | −0.00832 |
| HOLD | NRBP1 | 0.31337 | 0.32913 | 0.33338 | +0.02001 |
| HOLD | CNIH4 | 0.26249 | 0.27077 | 0.26988 | +0.00739 |
| HOLD | PGPEP1 | 0.50838 | 0.51044 | 0.51471 | +0.00633 |

GNN imputation moved TUNE from 0.75173 to 0.73815 and HOLD from 0.27318 to 0.27987. The MLP reached 0.28010 on HOLD. Cyclically shuffling GNN fills within split yielded 0.67478 and 0.25619. A single shuffle on seven genes gives a diagnostic, with limited inferential value. Covered predictions reproduced the baseline within tolerance. A stronger downstream test would train the response model with whole-node masking and evaluate on fresh queries.

## Why the first gate lost

The first experiment tested feature scaling. It gave both models the same corrected graph. Neither received an objective for reconstructing missing edges.

| Group | Control with global scales | Per-gene gate | Difference |
|---|---:|---:|---:|
| TUNE, 82 | 0.672733 | 0.671836 | −0.000897 |
| HOLD, 272 | 0.630007 | 0.629392 | −0.000615 |
| HOLD, 267 covered | 0.636689 | 0.636136 | −0.000553 |
| HOLD, 5 missing | 0.273181 | 0.269295 | −0.003886 |
| HOLD, 8 historical losses | 0.471638 | 0.465179 | −0.006459 |

The gate trailed on both full splits in all three seeds. The HOLD interval for the difference is [−0.001328, +0.000029]. The control won 141 of 272 queries. The gate had finite nonzero gradients. On the 267 covered HOLD genes, its average multiplier was largest for annotations in every case. It downweighted both interaction sources on 261 of them. The mean multipliers were 1.181 for annotations, 0.899 for STRING and 0.884 for the physical block. The two sources’ own availability flags are redundant with their intercepts whenever their logits are active. This broad shift and parameter redundancy help explain what the model fitted. They leave causal attribution of the score drop open.

Covered genes account for 88.4% of the net HOLD decline. DYNLRB1, MTPAP, VPS29 and RBX1 account for 80.3% of the net decline when ranked after scoring. Both arms yield 174 distinct direct student inputs among 175 missing profiles in all three seeds. Neither eliminates the final collision. A separate [coverage rule](routing.json) using archived masked STRING on covered queries and the RTX dual model elsewhere scored 0.67485 on TUNE and 0.62938 on HOLD. This mixes hardware and training runs and was explored after scoring.

## Why the four hubs disappeared

All 175 genes with an empty STRING profile receive the same nonzero vector after centering and projection. Among the 8,228 original nearest-neighbor choices, 880 pointed to empty profiles. ABCG1, ABHD11, ABHD17A and ACOT12 accounted for 876 of them. There were 237 affected queries, including 62 with STRING information of their own.

Both experimental arms use the same correction. An empty raw profile gets a zero block after projection and is excluded as a query and candidate in that relation. The 1,882 covered genes retain four eligible neighbors each. The corrected STRING graph has 7,528 choices, zero to empty profiles and a maximum load of 38. A separate physical interaction graph supplies 8,200 choices. A nonempty physical profile can reflect provider metadata alone. Of 175 STRING-empty genes, 169 have a physical profile, including every missing-STRING query in TUNE and HOLD. The six without either profile are all in FIT.

The [graph audit](audit.json) checks the root and split order, support in each raw input, and the compiled neighbor lists. OR2T29 and OR2T5 share the same supported annotations and masked direct inputs. Both are in FIT. These calculations concern the direct student inputs and first-hop edges. They say nothing about a biological interaction between those two genes.

## Methods

Training used the rebuilt SVD256 MIL experiment with 1,703 FIT perturbations, 82 TUNE perturbations and 272 HOLD perturbations. All six RTX fits use epoch 16, seeds 123464, 123465 and 123466, a masked proxy loss weight of 0.1, pooled processes at rank 32, zero propagation depth, and the same residual reliability adjustment. The two arms share the teacher inputs and training procedure, initial core, graph topology, response basis and minibatch schedules. Each fit trains its own parameters. HOLD targets stayed on the scoring host.

The control combines trainable annotation features from 6,766 columns, STRING112 and physical112. Its retrieval model already learns global relative scales. The new [gate](fusion.py) adds 522 coefficients. It uses the 256 annotation coordinates, two log-transformed block norms, two availability indicators and an intercept to predict two log odds relative to annotations. Softmax distributes mass across available blocks. Each block is multiplied by the square root of its probability times the number of available blocks. At initialization every available multiplier equals one. A missing PPI block always has multiplier zero. With both PPI sources absent the annotation multiplier stays at one.

The gate feeds the student query encoder and both sides of donor retrieval. Gradients can also change the shared annotation encoder and its dynamic proxy scores. The multipliers describe feature scaling. Prediction attribution requires a separate intervention.

Each score is a Pearson correlation across 5,000 response genes for one perturbation. We average queries and seeds equally within each group. Paired 95% intervals resample perturbations 20,000 times after averaging the three seed-specific differences for each query. They condition on these fits and omit selection and multiplicity adjustments. HOLD informed earlier development, and the eight historical losses were selected on earlier HOLD results. All subgroup comparisons are exploratory.

## Reproduction and checks

The [design](design.json) fixes the RTX comparison. [VIPER dispatch](https://github.com/pvd232/rico-rebuild/blob/e5ce98cbf2d7761b057834e369318a9674069695/controller.py) checks the submitted files, starts the paired jobs and records the launch. [VIPER scoring](https://github.com/pvd232/rico-rebuild/blob/9c31d4f3da9451c6b686464b8eb08ac7109a1a4d/benchmark.py) checks the dispatch receipt and input hashes and runs the [paired scorer](score.py) in a benchmark stage. The [checkpoint audit](secure.sh) compares model, teacher, snapshot and prediction digests, then reads each cloud archive back and verifies its contents. The [geometry check](inspect_gates.py) reconstructs the student inputs from the saved parameters and checks the recorded gate values. The launch files record the specific worker and SSH socket used for this run.

The focused gate test verifies exact identity at initialization, finite gradients, zero masking and per-row independence. Ruff and Pyrefly find zero errors in the experiment directory. The full repository scans each exited 1 with pre-existing findings outside this change. Ruff reported 1 active and 629 archived findings. Pyrefly reported 125 active and 621 archived errors.

## Inputs and provenance

Run ID: 01MADFSXTK12AFAK3H78JD3PT4

The benchmark used one Spot RTX PRO 6000 Blackwell in Taiwan, deployed through a private copy of vp with Hyperdisk Balanced selected for G4. The worker and boot disk were released. The installed CLI and the default model remain unchanged.

| Evidence | VIPER run |
|---|---|
| Paired training dispatch | [01MADE9J2F73Y2AN9PAJHZDVZR](receipts/fusion_spot_1221.receipt) |
| Checkpoint locations, hashes and geometry | [01MADFNKC0RBGPQZ5Z5K8G87A5](receipts/fusion_evidence_1221.receipt) |
| Paired benchmark | [01MADFSXTK12AFAK3H78JD3PT4](receipts/benchmark_fusion_1221.receipt) |
| Hidden-node dispatch | [01MADFGPWY52EXQS5HWF5SY6VX](receipts/fusion_recovery_1221.receipt) |
| Frozen query intervention | [01MADFP1GWMG065Y6727DAQMGR](receipts/fusion_intervention_1221.receipt) |
| Graph weights, predictions and diagnostic evidence | [01MADFTYQ6JJ6DVD1ZQ7FPSZXG](receipts/scores_recovery_1221.receipt) |

The [input audit](audit.json) pins the raw data. The [benchmark results](summary.json) provide digests for the two target files, coverage data, comparison scores, six models and six teachers. The [recovery configuration](intervention.json) binds the graph weights to the [query intervention](intervene.py). [Student geometry](geometry.json) links each comparison to its model digest.

The first benchmark attempt failed during artifact loader import verification. We moved workspace-specific imports inside the relevant functions, then reran verification and publication. The paired CSV and summary matched the earlier computed bytes. The committed recovery code adds a type override and explicit pickle exclusion. Apply [executed.patch](executed.patch) with patch -p1 in this directory to reproduce the exact recovery source pinned by the intervention. The VIPER archives retain the executed sources. The [recovery launcher](https://github.com/pvd232/rico-rebuild/blob/c59ab767d743924bca81b2146a825cf014d7980e/controller.py) and [intervention launcher](https://github.com/pvd232/rico-rebuild/blob/4535b88650391dae96ec6dd81ae5da6aaebe0bd2/controller.py) record dispatch separately from the benchmark.
