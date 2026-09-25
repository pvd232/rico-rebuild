# FIT/TUNE decoded-response and gradient audit

## Existing versus missing diagnostics
The earlier architecture-score audit already measured decoded FIT global PD on
256 fixed FIT perturbations with self donors excluded: incumbent 0.428498 versus
heterogeneous retrieval 0.425973. It was a checkpoint spot check in a different
experiment, not simultaneous FIT/TUNE decoded-response and donor-KL trajectories.

Diagnostic Actions run 36192314823 reproduced all three full-context multimodal
graph trajectories and the canonical AG-off MLP from source run 36185747873.
All four selected checkpoints and policies matched the original exactly.

## Matched trajectories
Metrics below are means across seeds 123457/123458/123459, for the same post-update
state. FIT uses all 1,427 query perturbations, explicitly excluding each self donor
before either softmax or adaptive-temperature calculation. TUNE uses 357 queries
against FIT donors only. The deployment policy is fixed to each seed's original
checkpoint policy throughout its diagnostic trajectory. Global PD includes the
predicted gene shift. TUNE coefficient-derived donor targets are evaluation-only.

| Updates | FIT donor KL | TUNE donor KL | FIT decoded PD | TUNE decoded PD |
|---|---:|---:|---:|---:|
| 0 | 1.574097 | 2.751821 | 0.411756 | 0.336878 |
| 20 | 1.466661 | 2.777956 | 0.416145 | 0.335787 |
| 60 | 1.142285 | 3.025509 | 0.428912 | 0.330137 |
| 120 | 0.792116 | 3.620029 | 0.439289 | 0.319392 |

Mean global MSE changes from 0.002444292 to 0.002388525 on FIT and from
0.002991298 to 0.003128163 on TUNE. All three seeds show better FIT donor matching
and decoded PD but worse TUNE donor matching and decoded PD.

## Backpropagation and isolated initialization test
The zero-initialized output readout blocks gradients to all four graph layers on
the first backward pass only. At backward passes 2 and 10, all 56 graph parameter
tensors have nonzero gradients for every seed. The original selected graph
checkpoints are steps [1,1,0], so they precede task-gradient updates to those layers.
The permanently frozen Hopfield weights do not detach its input gradients.

After inspecting the diagnostic trajectory, run 36192541861 tested the same graph,
loss, optimizer, frozen Hopfield, and selection grid with a small nonzero readout.
Its initial residual norm is calibrated using FIT features only to 0.1% of the FIT
identity norm. This deliberately changes the initial function slightly. All 56
graph parameter tensors receive nonzero KL-only gradients at backward pass 1 in
all three seeds, separate from the drift-penalty gradient.

| Initialization | Mean TUNE | Canonical HOLD | Mean HOLD | Selected steps |
|---|---:|---:|---:|---|
| Zero output matrix | 0.336904079 | 0.571224658 | 0.570680712 | 1,1,0 |
| Small nonzero output matrix | 0.336901506 | 0.571222120 | 0.570678830 | 1,1,0 |

Removing the one-update gradient delay did not improve this comparison. The later
trained representations still fit FIT better and TUNE worse. This supports an
overfitting/generalization diagnosis, not a persistent autograd disconnection.
It does not establish which of supervision, frozen-adapter geometry, or feature
information regimes causes the transfer failure; forcing later checkpoints is not a repair.

## Code and provenance
`src/rico/research/ag_context_pair/learning_audit.py`: `metrics` measures both
training-temperature and calibrated readouts, matched/global PD and MSE; `run_one`
records gradients and preserves TUNE-only checkpoint selection; `verify` replays
selected predictions in a fresh process before Viper Cloud publication.

Both Actions runs succeeded. The diagnostic replayed eight selected prediction
matrices; the initialization comparison replayed six, all bitwise exact.
Viper workspace: `pvd232/rico_rebuild`.
Diagnostic snapshot: `2ffa53e1aad473cac6ebf374338c3d1ddfef31972a69065a4fbd097239d07f62`.
Initialization snapshot: `414fc9db1a927d917c318637edab02ce2a945520d45402b872ca10d0d21303bd`.
Full histories, gradient records, verification receipts, and cloud references are
indexed at `provenance/alphagenome_context_pair/learning_audit/`.
