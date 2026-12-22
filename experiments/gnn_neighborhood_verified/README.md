# Where should neighborhood supervision enter the graph?

This branch starts a new, independent experiment. It uses the [reviewed protocol](protocol.md) and the five reviewer amendments below. No earlier pilot supplies an arm, a gradient decision or an epoch count.

| Arm | Change | Comparison |
|---|---|---|
| R | Fresh deterministic replay of the archived direct STRING model | Validate the execution stack |
| U | Zero missing STRING rows after scaling. Keep the base recipe | Corrected control |
| A | Start from U and update only the annotation projection for 180 full-bank steps | Sequential continuation |
| B | Add neighborhood supervision on the pre-graph projection | Joint training before the graph |
| C | Supervise the 128-dimensional graph query | Joint training after the graph |
| D | Split one gradient budget equally between B and C | Joint training at both locations |

The first seed is 123464. Seeds 123465 and 123466 require a passing pilot. Keep HOLD outcomes on the scoring host. The worker can produce unlabeled forecasts. The HOLD command stays disabled pending evidence review.

## Decision and evidence

Choose on adjusted epoch-16 TUNE, or update 180 for A. Keep the three-seed rule and incumbent comparisons in the protocol. A placement claim requires C to beat both B and U in the mean and on at least two paired seeds. A ranking alone cannot establish this. Suppression on at least eight of the fourteen epoch-five steps pauses the affected branch. An engineering pause has no direction of effect.

| Reviewer | Instrumentation or restriction |
|---|---|
| Replay | Capture the production retrieval call at epochs 4, 8 and 16. Check unmodified predictions and the single 0.975 multiplier. Save raw similarity, production and adjusted weights, stable FIT-index top 16, ties, target mass and all 81 mismatched TUNE targets per query. |
| Masking | Independently perturb packed and proxy sources. Test a visible root before normalization, warm and cold caches, a changed hidden set and a changed projection. |
| Optimization | Log limiting blocks, both branch shares, gross and combined norms including vetoes. Compare clipped AdamW updates before constraints against a clone of the same weights and moments at steps 58 and 224. Check chunking and the separate gain step on a small fixture. |
| Study design | Report the selection separately from paired C−B, C−U, C−A, D−B and D−C intervals. Use identical resamples with seed 1221. |
| Attribution | Treat zero injection as an inference diagnostic. A graph-branch claim requires the matched detached control. A relation-specific claim additionally requires the parameter-only intervention with fixed coefficients. Neither claim is authorized by this pilot. |

## What the checks establish

* [Neighborhood.lean](lean/Neighborhood.lean) proves exclusion under an explicit response-read interface, bounded hit counts, the quarter-budget implication and the strict stopping threshold. [Recount.lean](lean/Recount.lean) validates and recounts the ordered bank.
* [Pearson.lean](lean/Pearson.lean) decodes the stored binary32 values, recomputes integer centered products and checks one signed square bracket per query. The proof gives uniqueness of the accepted scaled integer. The rational VIPER mean uses those integers, truncated toward zero with error below 10⁻¹² per query. Resolve any ambiguous ordering before selection.
* [measures.py](measures.py) binds each metric to a pinned Lean definition. [run.py](run.py), [score.py](score.py) and [gate.py](gate.py) require certified results, recover the metric from VIPER and check producer lineage. The gate checks the minimum block slack and per-branch suppression among the first 70 steps.
* The GPU trainer is a separate producer. Its execution, floating-point kernels, construction of the ranked bank, trace collection and link from predictions to checkpoint remain empirical trust boundaries. A scalar certificate covers its supplied inputs. It cannot establish end-to-end training correctness or an improvement in generalization. Raw logs and unverified scores have diagnostic status only.

## Running the checks

Use the project environment, Lean toolchain and private pinned inputs. Run commands from the repository root on the controller.

```sh
d=experiments/gnn_neighborhood_verified
(cd "$d/lean" && lake build Neighborhood && lean Pearson.lean)
.venv/bin/python -m experiments.gnn_neighborhood_verified.prepare_fit
.venv/bin/python -m experiments.gnn_neighborhood_verified.run
bash "$d/submit.sh"
```

The controller checks the worker against its provisioning receipt and verifies the inputs from [reference.sha](reference.sha). Use a fresh directory for a new run. On the worker, wait for R.done and verify the arm manifest before the first fit.

```sh
bash fit.sh U 123464
env/bin/python -m placement.monitor U 123464 16
bash paired.sh B 123464
bash paired.sh C 123464
bash paired.sh D 123464
```

Review each gate before expanding. Copy the private outputs to the controller under inputs/gnn_fresh with their relative paths and verify their hashes. The R predictions go in the R subdirectory. Use the corresponding letter and seed for additional scores.

```sh
.venv/bin/python -m experiments.gnn_neighborhood_verified.score R 123464
.venv/bin/python -m experiments.gnn_neighborhood_verified.gate B 123464
```

The [journal](JOURNAL.md) distinguishes completed evidence from pending checks. Git contains code, declarations, proofs, hashes and compact observations. Raw response files and model tensors stay in private storage.
