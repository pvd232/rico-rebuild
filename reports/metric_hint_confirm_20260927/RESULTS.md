# Fixed-recipe second initialization

The fixed epoch96 endpoint was HOLD0.579167195339, TUNE0.348722747377. It did not reach0.58, so the first0.580124result is not confirmed as stable across these two initializations.

| Epoch | HOLD | TUNE |
|---:|---:|---:|
| 0 | 0.530608437 | 0.316051528 |
| 8 | 0.575580699 | 0.345940576 |
| 16 | 0.576641579 | 0.347643652 |
| 32 | 0.579221567 | 0.349061653 |
| 64 | 0.579076113 | 0.348820082 |
| 96 | 0.579167195 | 0.348722747 |

The recipe,96epoch endpoint, data, minibatches and augmentation were fixed. Only initial student/GNN weights and the orthogonal metric rotation changed. Every Linear weight differed from both the first random initialization and the historical trained student. The old predictor supplied training targets; teacher/upstream/readout stayed fixed.

Run36364657948, source dc568a93cda3edc12db30538ca9c2bef9100c996. All7checkpoints and source targets/initializations replayed exactly, maximum error0. All88cloud files verified; revision:98568c869df76e6519dfe0aac420d73e3e524acc40a0298e5df7533c5116fbb3. This is the same development HOLD population, not an independent test set. The fixed epoch96 checkpoint is selected/student.pt even though epoch32had a slightly higher observed score.

The subsequent [paired continuation](../metric_hint_finish_20260927/RESULTS.md) tested hint weight10 on both fresh trajectories, with identical64epoch schedules and exact optimizer/RNG restoration. At the fixed total epoch160 endpoint, first/second initializations reached HOLD0.580274956/0.580069087. This resolves the threshold failure for the extended recipe in these two initializations; the historical epoch96 failure above remains part of the record. The [final candidate receipt](../metric_hint_finish_20260927/fresh_candidate.json) is separately pinned, and the original authoritative freeze is unchanged.
