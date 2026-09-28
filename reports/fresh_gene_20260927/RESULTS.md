# Fresh observed FIT gene objective and teacher-loss balance

This panel did not improve the fresh response-supervised candidate. No previous predictor weights, probabilities, queries or activations were used as targets. Every model starts with a fresh teacher and student/GNN/metric. Fixed upstream biological/preprocessing inputs are retained.

| Arm | Best checkpoint | TUNE | HOLD |
|---|---|---:|---:|
| balanced_control | balanced_control_student16 | 0.348252003036 | 0.579686454896 |
| balanced_gene02 | balanced_gene02_student16 | 0.348373357251 | 0.579663470801 |
| balanced_gene1 | balanced_gene1_joint4 | 0.348653414629 | 0.579455322828 |
| gene1_teacher1 | gene1_teacher1_joint4 | 0.348657925287 | 0.579471928467 |

The added loss compares the final predicted 5,000-gene vector (gain 1.1 and fixed predicted-control shift included) with actual observed FIT global deltas. It matches the deployed PearsonDelta calculation to 1.23e-8. TUNE/HOLD response arrays are evaluation-only.

Teacher and student metric gradients have cosine 0.987–0.989. The teacher gradient is larger before weighting, but these losses do not oppose one another. Lowering the joint teacher weight from 1 to 0.1 and adding gene-space PearsonDelta did not improve HOLD. Continued joint training reduced generalization.

All 40 checkpoints were replayed in a fresh process: maximum key/prediction/metric error 0. Gradient recomputation matched ordinary backpropagation exactly in preflight. All 207 cloud files were individually verified.

Executed source: 9db895e7f8b69ecbe8a0019789f8ba5ce1f62bba. GitHub run: 36369064684. ViperCloud revision: 1c7547bacbc0a43a0c0e4595a113bdb297427eefd4a8beebb5a79d43dfd006de.

HOLD was used for adaptive development selection. This is not an untouched final test. Ensembles remain prohibited; the original frozen go-forward pointer is unchanged.
