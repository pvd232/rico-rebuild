# RICO information study | Stage 1

[Reviewed plan](JOURNAL.md) · [Receipt](receipt.json) · [TUNE](tune.csv) · [HOLD](hold.csv)

All three independent reviewers approved plan SHA-256 `9309f706467b72687aa180d807e6a3f1069c5450aee20f59d5886a76ffd4b1af` before launch. They reviewed statistical validity, MIL design and VIPER provenance. The review applied to the staged plan and CPU launch. This is a direct CPU pilot. It has no VIPER verification or Lean certificate.

## A graph-conditioned representation helps both simple readouts

Mean Pearson Δ across perturbations. The last two rows average over three frozen G checkpoints.

| Representation | Linear TUNE | Linear HOLD | 32-NN TUNE | 32-NN HOLD |
|---|---:|---:|---:|---:|
| Supported annotations | .601443 | .556972 | .583180 | .554637 |
| FIT SVD256 | .551826 | .523599 | .582284 | .554553 |
| Ridge Family64 | .614696 | .570283 | .621290 | .584903 |
| G, injection bypassed | .607389 | .561540 | .626185 | .588682 |
| G, full query | .623559 | .575148 | .638097 | .603086 |

Full minus bypassed HOLD was **+0.013608** [0.005798, 0.021829] for linear ridge and **+0.014405** [0.007583, 0.021439] for 32-NN. Against Family64, the linear difference was +0.004865 [−0.007168, 0.016443] and the neighbor difference was +0.018183 [0.007932, 0.029456]. Both graph arms come from a graph-trained parent. Observed FIT responses enter the G representation through its neighbors. The comparison measures use of graph injection in these checkpoints. It does not isolate whether this topology beats an equally informed alternative.

## Does a new teacher benefit from cell variation?

Six freshly initialized teachers, five epochs each. Within each paired seed, the two training conditions use the same up-to-32 sampled cells per gene, the same initialization and the same update order. A separate ridge student predicts each teacher's keys from Family64. Only FIT donors receive cell bags. Every arm retrieves the same full-population historical matched responses.

| Training | Donor keys at inference | TUNE | HOLD |
|---|---|---:|---:|
| Original | Original | .637937 | .595759 |
| Original | Repeated mean | .637677 | .594083 |
| Repeated mean | Original | .641527 | .597466 |
| Repeated mean | Repeated mean | .637727 | .594568 |

The primary training effect at fixed mean inference was **−0.000485** [−0.001747, +0.000691]. It is inconclusive and misses the equivalence criterion. At original inference, training on original bags changed HOLD by −0.001707 [−0.003162, −0.000312].

Supplying real cells at inference improved HOLD by +0.001676 [0.000381, 0.003089] after original training and +0.002898 [0.001349, 0.004526] after mean training. The interaction was −0.001222 [−0.002687, +0.000250]. The apparent advantage of mean training followed by real cells is exploratory. This pilot offers no positive evidence for the proposed training regularization mechanism. Test the full teacher and MIL student together before making a claim about production training.

## Scope and audit

The 18 probe and 12 teacher prediction arrays were hashed before grading. The receipt records target hashes, input hashes, predictions, checkpoint and sampling hashes, per-run scores and 20,000-draw paired gene intervals with seed 1221. CSV columns average over seeds. Teacher column names list training first. K562 HOLD has informed prior development. These intervals condition on the fitted models.

The pilot used CPU PyTorch, a diagnostic student, fixed full-data supervision and precomputed representations. It changes the bags seen by the teacher only. It is neither an end-to-end training budget curve nor a new cell-line replication. Further stages remain prospective. The next experiment is the four-condition native refit in the journal.
