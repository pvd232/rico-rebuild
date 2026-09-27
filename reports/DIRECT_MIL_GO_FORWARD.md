# Direct-MIL go-forward configuration

Decision recorded 2026-09-27: **F+C teacher + original spectral G appended to the student, shift ridge penalty 1000**, selected explicitly by the user. **HOLD Pearson Delta: 0.5791774796.** TUNE is recorded as a diagnostic and does not gate the go-forward choice.

The authoritative pointer is [direct_mil_go_forward.json](../configs/direct_mil_go_forward.json). The complete immutable freeze is [frozen_direct_mil_fc_spectral_candidate_2026-09-27.json](../configs/frozen_direct_mil_fc_spectral_candidate_2026-09-27.json).

## Architecture

| Component | Selected configuration |
|---|---|
| Teacher cell identity | Family64 + FIT-standardized predicted Control64 |
| Teacher response input | Response64 |
| Teacher | Latent128, four attention heads, up to 192 FIT cells; original additive conditioning and attention pooling |
| Student input | Family64 + standalone PPI112 + original spectral G64 = 240D |
| G | Original spectral-PPI KNN–PPI–GNN/GenePT graph; top4 neighbors, two message steps, KNN16 seeds |
| Student training | K1; graph and student trained jointly for 16 epochs |
| Control shift | Original cluster predictor; ridge penalty **1000**, saved array `beta_1000` |
| Canonical seed | 123460 |

## Pinned result and checkpoint

| Metric | Value |
|---|---:|
| HOLD Pearson Delta | 0.5791774796 |
| HOLD change versus plain F+C / shift1000 | +0.0016124222 |
| TUNE Pearson Delta, diagnostic only | 0.3480774938 |

This is the existing canonical checkpoint. Its graph/student state SHA256 is `8aaf98ef8ec01467c0df6f1a5d6a174d2b47a117b85c88f86e395aba1674f904`. The saved `student.pt` contains the full `GraphStudent` state, including learned graph modules.

- Training source: `7babc7a0a9b30f0f1f5f30484e8e7bbf57b0a6f0`; [run 36281523593](https://github.com/pvd232/rico-rebuild/actions/runs/36281523593).
- Verified replay source: `167c9b83d414403ab7f4ff954b53c2df9590d8ca`; [run 36290638911](https://github.com/pvd232/rico-rebuild/actions/runs/36290638911).
- ViperCloud revision: `2827527824bf6ac4baf07e119b35625c06b543683ac5d0c5cf374377e09ee341`.
- Checkpoint path: `experiments/direct_mil_fc_shift_confirmation/36290638911-1/models/123460/fc_graph_spectral/student.pt`.
- Full teacher, teacher keys, graph assets, shift coefficients, and upstream hashes are pinned in the freeze.

The saved independent-process replay reproduced the selected predictions and scores exactly (maximum error 0). All 98 files in the cloud snapshot were verified. This configuration has one evaluated canonical seed; the earlier plain F+C three-seed statistics belong to that separate model.

## Decision precedence

This is the baseline for subsequent work in the Direct-MIL architecture stream. It supersedes earlier recommendations for plain F+C and the teacher mean-pooling candidate. Historical experiment files retain their original measurements and panel selection rules. Future go-forward comparisons in this stream prioritize HOLD; a lower TUNE score is not a veto.
