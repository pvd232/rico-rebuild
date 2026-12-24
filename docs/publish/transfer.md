# Does the heterogeneous graph transfer to Hopfield?

23 December 2026 • Exploratory K562 CPU experiment • [Budget protocol](efficiency.md) • [Source graph](../../experiments/gnn_neighborhood_verified/replication/METHODS.md)

Across three frozen G checkpoints crossed with three fresh Hopfield seeds, graph-conditioned Hopfield averaged **0.620822 HOLD**, up **0.013745** over ridge [0.006019, 0.022343]. The gain was positive in all nine comparisons with the corresponding ridge seed. It survives removing the five largest per-gene gains (+0.007114). The full query beat the same encoder with graph injection zeroed in all nine comparisons, averaging +0.007908 [0.002706, 0.013546]. The nine fits share data and three ridge comparators.

[Paired TUNE scores](paired_tune.csv) · [Paired HOLD scores](paired_hold.csv). Columns average over the three Hopfield seeds within each graph parent. The message-only and reduced-bank columns use G 123465. MIL uses the same single parent. Its reduced-donor columns average three bank draws.

## Transfer

The [Hopfield input layout](../../src/rico/domain/hopfield/asymmetric/retrieval.py) accepts either one or two blocks of 64 query coordinates. Keep the 64-dimensional donor key in the middle of the 192-wide input. Use both outer blocks for the frozen 128-dimensional MIL query. FIT-standardize every input variant before training the shared Hopfield encoder. Transfer no MIL decoder.

| Frozen feature source | TUNE | HOLD |
|---|---:|---:|
| Matched ridge Family64 | 0.657385 | 0.607077 |
| G 123465, 64-dimensional graph message alone | 0.667676 | 0.599201 |
| G 123465, message zeroed before projection | 0.659759 | 0.612502 |
| G 123465, graph-conditioned query | 0.666247 | 0.620286 |
| G 123464, graph-conditioned query | 0.662216 | 0.619178 |
| G 123466, graph-conditioned query | 0.664100 | 0.623002 |
| All three G parents, injection off | 0.656742 | 0.612913 |
| All three G parents, injection on | 0.664188 | 0.620822 |

For the initial G checkpoint (123465), the paired HOLD gain over ridge was +0.013210 [0.004871, 0.022246], positive for 170/272 queries. Dropping its five largest gains left +0.006640. Its gain over the same-width zero-injection query was +0.007784 [0.002393, 0.013459]. The graph message alone lost 0.007876 against ridge despite higher TUNE. The joint query carries direct STRING112, supervised annotation features and a graph-conditioned nonlinear projection. Only the full vs zero comparison holds width, training history and direct paths fixed. Both use a graph-trained parent.

## How much donor memory is needed?

| FIT perturbations | Ridge TUNE / HOLD | G 123465 TUNE / HOLD | Frozen G MIL TUNE / HOLD |
|---:|---:|---:|---:|
| 426 | 0.614330 / 0.577293 | 0.623239 / 0.587022 | 0.642202 / 0.605628 |
| 852 | 0.640177 / 0.596893 | 0.649361 / 0.608212 | 0.664458 / 0.623673 |
| 1,277 | 0.651727 / 0.602986 | 0.660715 / 0.615253 | 0.672520 / 0.629166 |
| 1,703 | 0.657385 / 0.607077 | 0.666247 / 0.620286 | 0.676329 / 0.633011 |

For each optimizer seed, use the corresponding NumPy default_rng permutation of the FIT rows, taking nested prefixes. Refit Hopfield from scratch on each subset. Restrict the fixed teacher to retained rows and columns, renormalize, and retrieve only retained values. For MIL only mask the final retrieval logits and renormalize, leaving the whole upstream network and graph intact.

At 852 perturbations, G Hopfield exceeds full ridge by 0.001136 on average, interval [−0.007531, 0.010512]. Just 108/272 queries improved and the median is −0.003580. This does not establish parity at half the experimental cost. Both priors, donor transforms and the source teacher used the full FIT set. These are conditional data-efficiency curves. A training sample-efficiency claim requires [refits before representation learning](efficiency.md).

## What does the MIL teacher extract from cells?

For G 123465, reconstruct the 1,703 donor keys from 239,844 projected FIT cells. Change only the teacher bag and recompute the final retrieval, decoder and residual. Keep trained weights, graph, measured response bank, noise estimates and all labels fixed. Use the raw residual readout throughout without the separate reliability reweighting.

| Bag input | Mean key cosine to original | TUNE | HOLD |
|---|---:|---:|---:|
| All cells | 1.0000 | 0.676329 | 0.633011 |
| Repeat exact mean, unchanged bag size | 0.9033 | 0.677311 | 0.633516 |
| Permute each coordinate independently within each bag | 0.9623 | 0.675976 | 0.632889 |
| 1 cell | 0.2974 | 0.654553 | 0.609023 |
| Up to 8 | 0.6321 | 0.673595 | 0.629466 |
| Up to 16 | 0.7523 | 0.675777 | 0.631626 |
| Up to 32 | 0.8635 | 0.676593 | 0.632189 |
| Up to 64 | 0.9453 | 0.676052 | 0.632398 |

The repeated-mean intervention moves key vectors, but the average correlation between the original and modified HOLD predictions is 0.998843. Its score change is +0.000505 [−0.000277, 0.001355]. Removing cross-coordinate dependencies changes the score by −0.000122 [−0.000546, 0.000284]. This is consistent with averaging away sampling noise being useful. It leaves open a training benefit from cell diversity. The model still has full-population targets and other paths to measured responses.

Use one within-bag permutation without replacement (NumPy default_rng 1223 in FIT order), with prefixes capped at available size. The smallest bag has five cells. Shuffle projected coordinates using independent random ranks in each column (PyTorch seed 1223 + FIT index). This preserves coordinate marginals, not gene marginals. The curves measure teacher sensitivity at inference. A new teacher and student trained on repeated means are the decisive next comparison.

## Audit

- Source code at 7edde8ee. Match G epoch 16 [checkpoint hashes](../../experiments/gnn_neighborhood_verified/replication/lock.json). Apply the [175-row STRING correction](../../experiments/gnn_neighborhood_verified/placement/correct.py), use the archived dynamic proxy path, and exclude the root from its own observed donors. Supervised initialization still saw FIT outcomes. Read the 64-vector before graph_input and the normalized 128-vector after the student projection. Bypass injection by applying the same student directly to its identity features.
- Recover ridge from the first 64 columns of [H's initialization](../../experiments/gnn_neighborhood_verified/placement/family_init.py) at 123465. Apply both maps to the 6,766-feature design with 403 unsupported columns zeroed. Use the archived October [Hopfield keys and teacher](../../experiments/hopfield_certification_20261007/bundle.json) and the historical matched response_deltas from the prepared MIL input with SHA-256 863d1598db88156453882313bf1f8e57cb5116f58964fd8cadaa2cf28efff5e1. Check exact gene and split order. The graph was trained on rebuilt data. This hybrid comparison differs from a native October checkpoint replay.
- Use [calibrate_loss and fit_encoder](../../src/rico/domain/hopfield/asymmetric/training.py) on CPU, recalibrating KL and MSE for each prior. Seeds 123457–123459, 50 updates, training temperature 0.075, fixed readout temperature 0.07, top min(1600, bank size). Every fit selected update 50 over update 1. Independent NumPy rescoring agreed within 1.5e−15. Zero shift. Grade on the common evaluation targets from the graph replication. No hyperparameter search. Average scores, never predictions.
- For G 123465 the replayed TUNE donor weights differ by at most 0.000059 from the archived GPU trace. Minimum per-query correlation with the original raw TUNE predictions is 0.99999993. Recreated full-cell keys agree within 2.4e−7 maximum absolute error. CPU replay is approximate. Bootstrap 20,000 paired draws over perturbations after averaging seeds (1221). Intervals condition on the fitted models, one split and the tested subsets. HOLD has informed development. No new VIPER certification.
