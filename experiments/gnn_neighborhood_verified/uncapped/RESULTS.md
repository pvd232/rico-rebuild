# A larger retrieval gradient improved top-16 overlap and lowered TUNE Pearson

At epoch 16, fixed-weight F trailed capped E by 0.001536 on mean Pearson correlation. F improved 32 of 82 queries against E, with a median change of −0.000745. The comparison uses a single matched seed, 123464. HOLD remained sealed.

| TUNE metric | U | E | F |
| --- | ---: | ---: | ---: |
| Mean Pearson after reliability adjustment | 0.668988 | 0.669173 | 0.667638 |
| Mean Pearson before adjustment | 0.668342 | 0.668517 | 0.666914 |
| Target neighbors among 1,312 top-16 slots | 825 | 829 | 860 |
| Raw probability on the target 96 | 59.67% | 59.49% | 57.55% |
| Effective donor count before adjustment | 63.49 | 64.00 | 69.68 |
| Median auxiliary-to-reference gradient norm at query projection | — | 7.22% | 91.63% |

F used the fixed schedule for all 180 supervised updates. Global clipping never activated in any arm. Relative to E, F changed 201 of the 1,312 donor slots and moved 14.93% of probability mass on average. Both arms used the same target. Better top-16 overlap coincided with more diffuse weights and less probability on the target neighbors. The lower raw Pearson score was already present before reliability adjustment.

This test changed the scale and adaptivity of supervision together. It rules against adopting this fixed weight from the pilot. It leaves open whether a different weighting schedule or a different target would help. See [design](../UNCAPPED.md) and [paired results](F.json).
