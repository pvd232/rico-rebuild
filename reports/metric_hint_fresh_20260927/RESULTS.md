# Fresh initialization reaches0.58 with feature supervision

**Fresh student/GNN/full-metric HOLD:0.5801238875347665**, TUNE0.34798936133469505, epoch96. The first fresh model exceeds0.58 at epochs32/64/96. This preserves approximately the original0.580234 score with one learned inference scorer and no copied trained inference weights.

| Arm | Best total epoch | HOLD | TUNE |
|---|---:|---:|---:|
| continue_broad1_lr1 | 192 | 0.579492354 | 0.348874102 |
| continue_broad1_lr3 | 112 | 0.579753449 | 0.349045250 |
| fresh_hints01 | 96 | 0.578508753 | 0.348028292 |
| fresh_hints1 | 96 | 0.580123888 | 0.347989361 |

The matched broad1 model without hints reached0.579415 at96epochs. Adding hint weight1 raised the observed fresh score by0.0007086554; hint weight0.1 did not help. The architecture and initialization are shared. Hint weight1's epoch32/64/96 scores were0.580060504/0.580050024/0.580123888. The continuation arms did not reach0.58.

The extra training supervision matches the old predictor's graph output and internal MLP representations, in addition to query directions and donor probabilities. Targets are generated only on real/synthetic FIT inputs. No trained parameter value is copied into the fresh model, and the old predictor is absent at deployment. This is stronger distillation from that predictor, not independent discovery of its behavior. The response-cell teacher and upstream representations/readout are still fixed.

Use [fresh_candidate.json](fresh_candidate.json) for an unambiguous source/checkpoint/input receipt. Its checkpoint is explicitly checkpoints/fresh_hints1_e96.pt. The automatic panel winner and selected/student.pt remain the slightly higher original frozen baseline; they are not the fresh candidate.

Source:e716f052e10e7a2c01cd49796afc33a4068e1b12. Run36364079584 succeeded. All25checkpoints, FIT probabilities/query targets/hints/scales and initializations replayed exactly; loss and every parameter gradient matched the previous implementation when hint weight was zero. Forward hooks changed no predictions. All165cloud files verified; revision:4d3d704918dfd053ec0be392ff3f8f0d843c23e4cae500164a30bf7a70a3d617.

The fixed-recipe second initialization reached HOLD0.579167195 at epoch96, below0.58. The subsequent [paired stronger-hint continuation](../metric_hint_finish_20260927/RESULTS.md) reached HOLD0.580274956 and0.580069087 at the fixed total epoch160 endpoint. The [final candidate receipt](../metric_hint_finish_20260927/fresh_candidate.json) supersedes this epoch96 candidate. This remains the same development HOLD population, not an independent test. No ensembles; original freeze/pointer unchanged.
