# Matched initialization on the v2 heterogeneous graph

Use seeds 123464, 123465 and 123466. Retain the original [U and G pilot](../initialization/RESULTS.md) and report the two additional seeds separately. The primary endpoint is mean adjusted TUNE Pearson at epoch 16 across 82 queries, each scored over 5,000 genes in float64. Each fit uses 224 updates. The teacher keeps its SVD-based covariates. HOLD outcomes stayed sealed during training and selection. The requested HOLD grading follows the [locked TUNE choice](lock.json).

## Which graph is being tested?

The supplied Graph Training Protocol v2 (SHA-256 `003c45c8f46ddb1030fbcda975f34c1ff0174fe3efb93a4ff28336ba2cbb2eeb`, sections 2 and 5) describes the shared two-layer graph. The name `matched_unified_heterograph` refers here to that architecture. It is present in all arms. G tests the FIT-response start on that graph. This study introduces no new topology. The October heterogeneous graph variants and the conditional native STRING experiment in section 7 are outside the comparison.

The student combines 256 annotation coordinates with 112 corrected direct STRING features and injects a 64-dimensional graph message into its first hidden layer. Static STRING messages are off. Regulatory, region, DepMap and dynamic proxy paths remain available. All arms retain masked reconstruction. None adds neighborhood supervision. Evaluation genes may occur as prior-only graph neighbors. No TUNE or HOLD outcomes enter the initialization.

| Arm | Starting student projection |
| --- | --- |
| U | Top 256 FIT annotation singular directions |
| G | [Two gradient steps](../INITIALIZATION.md) predicting the first 256 centered FIT response PC scores |
| H (`matched_family64`) | [Ridge Family64](../placement/family_init.py) repeated four times to fill the 256 trainable columns |

H rebuilds the centered, whitened 64-dimensional response frame from the 1,703-row FIT memory. It uses the original ridge penalty 100,000 on standardized annotations. The trainer scales the design by the inverse square root of 6,766, so the equivalent dual system adds 100,000 / 6,766 to the diagonal. The resulting FIT projection is column-standardized. Four copies of each axis preserve annotation cosine at initialization. Each output column then trains freely. The starting map has at most 64 independent directions. The dense student, retrieval width, teacher, mask schedule and noise draws stay matched. This isolates initialization within the wider network. The historical native-width Family64 model selected a different checkpoint per seed and is a separate comparison.

## Checks and interpretation

Verify all prediction and checkpoint hashes, worker logs, selected epoch, graph configuration, ordered TUNE labels and replayed adjusted predictions. Match optimizer ownership, initial tensors except the student projection, hidden donor sets, batch ordering, noise, RNG states, learning rates, teacher keys and draws within seed. Confirm all 403 unsupported rows remain zero. Check H against the independent repository implementations of the response frame and grouped ridge on the same private inputs.

For the graph diagnostic, zero the trained graph injection matrix at inference, score the same queries and restore the matrix. A positive full-minus-zero difference indicates that the trained checkpoint uses the graph. This cannot estimate the effect of retraining without graph inputs. The interaction subtracts the zero-injection arm contrast from the ordinary arm contrast.

Compute paired differences within seed, then average each query's differences over seeds. Resample these 82 averages with replacement 20,000 times with NumPy default_rng seed 123464. Report descriptive 2.5th and 97.5th percentiles conditional on the fitted seeds. Include the median, number improved, mean after dropping the largest gain and symmetric trimming of five per tail. All 82 queries contribute to the primary number. TUNE has informed prior choices.

## Reproduction and evidence

Use the private inputs under `inputs/gnn_replicate` and `inputs/gnn_init`. Staged source manifests include reference artifacts. The machine allocation records, arrays and checkpoints stay private. Each worker checks its project, instance identity, input hashes and correction receipt before training.

| Fits | Worker source commit | Manifest |
| --- | --- | --- |
| Pilot U/G 123464 | f49f4b81 | [Pilot](../initialization/source.sha) |
| U/G 123466 | f6c4dd72 | [Paired](UG-123466.sha) |
| H across all seeds | 0d92ad18 | [Family64](H.sha) |
| U/G 123465 | 630a16d1 | [Separate workers](UG-123465.sha) |

A Spot interruption ended the first U 123465 attempt before collection. The replacement U and G were trained separately with the same inputs. The paired audit runs once both traces are available. Only complete, verified results enter the comparison.

Run the following from the repository root on the scoring host.

```sh
.venv/bin/python -m pytest -q experiments/gnn_neighborhood_verified/placement
.venv/bin/python -m experiments.gnn_neighborhood_verified.replicate
PYTHONPATH=src .venv/bin/python -m experiments.gnn_neighborhood_verified.family_check
```

The three targeted tests passed. The repository-wide [static scans](static/) retained full reports and file lists. Ruff and Pyrefly both exited 1 in each scope, with 1 and 125 existing findings across 397 active files and 629 and 621 across 53 archived files. No finding was in this experiment. This exploratory comparison uses runtime checks without Lean certification.

## HOLD scoring

The user requested HOLD scoring after the fits were underway. Freeze the TUNE leader and prediction digests for all nine epoch-16 checkpoints before using any HOLD labels. The higher-scoring alternative must beat U in mean TUNE and in at least two seeds. Report U, G and H regardless of the ranking.

Use the rebuilt 10,462-control reference on the scoring Mac. Match all 272 perturbation identities and compute Pearson correlation over 5,000 genes, with a second implementation using NumPy corrcoef. Average within seed, then across seeds. Use 20,000 paired perturbation resamples with seed 1221 for HOLD as specified in section 6 of v2. Report the eight previously selected genes, the other 264 and the STRING coverage subsets separately. The five missing profiles and the selected eight are exploratory. Prior use of HOLD limits generalization claims.

After persisting the TUNE summary as `replication/tune.json`, run the following once on the scoring host. Keep the immutable lock and commit it before grading. Replaying the second command rechecks the lock.

```sh
.venv/bin/python -m experiments.gnn_neighborhood_verified.grade lock
.venv/bin/python -m experiments.gnn_neighborhood_verified.grade grade
```
