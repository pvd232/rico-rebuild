# Retrieval temperature and direct neighborhood supervision

Seed 123464, static STRING enabled, original epoch-16 fit. This exploratory follow-up used the archived FIT bank and the same previously inspected TUNE and HOLD panels. It ran without VIPER certification. The original sweep remains closed.

## Temperature

The original graph continuation on the saved encoder reduced HOLD from 0.630229 to 0.624415. The TUNE-selected temperature multiplier of 0.95 brought it to 0.624733. Matching each query's original effective donor count brought it to 0.626298. This recovered 32% of the loss and left a deficit on both subsets.

For the global test we multiplied the production temperature by each factor in the grid, then selected the best mean TUNE Pearson per arm. For the per-query diagnostic we raised the original probability vector to a positive power and renormalized, solving for the reference effective count by bisection. The reference model supplies a count for each query without using its outcome. This preserves pre-correction rankings and requires the reference at inference. Both the program decoder and the reliability-weighted residual were recomputed. The replay reproduced the original predictions.

## Training

We kept the original FIT top-96 teacher and the same 180 updates, learning rate, seeds, 128 anchors and 341 graph masks. We computed only the anchor queries and scored each against all 1,702 other FIT keys via the production retrieval function, including the 0.975 temperature multiplier. The graph masks hide responses during message passing. At retrieval, each anchor excludes its own key. Cross-entropy uses the softmax before the residual correction. Both output prediction paths remain frozen.

| Arm | Starting projection | Updated parameters | TUNE | HOLD | Eight | Other 264 |
|---|---|---|---:|---:|---:|---:|
| M, prior control | Epoch 16 | Encoder via annotation loss | 0.669754 | 0.630513 | 0.567538 | 0.632422 |
| RW | Epoch 16 | Encoder via retrieval | 0.669792 | 0.630427 | 0.565135 | 0.632406 |
| RJ | Epoch 16 | Encoder and graph via retrieval | 0.632027 | 0.592372 | 0.429998 | 0.597292 |
| RG | Saved W180 | Graph via retrieval | 0.631774 | 0.594020 | 0.438378 | 0.598736 |
| RGK | Saved W180 | Graph and retrieval matrix | 0.621123 | 0.582432 | 0.429760 | 0.587058 |
| Matched RW | RW | M donor concentration | 0.669619 | 0.630760 | 0.563488 | 0.632799 |

After matching counts, RJ reached 0.609726 and RG reached 0.609937. The top donor agreed between RJ and RW on 68 of 272 queries. Concentration alone cannot account for the gap. The results do not establish that the changed rankings are the only cause.

The matched RW comparison with M was exploratory after examining the original results. Its HOLD gain was 0.000247 with a paired 95% resampling interval of [−0.001082, +0.001489]. The eight declined by 0.004050. All intervals condition on this seed and reuse the same 272 queries, with 20,000 paired draws. These results do not justify replacing M.

## Files

- [Metrics and grid](metrics.json) include all scores and paired contrasts. The grid lists pairs of temperature multiplier and mean correlation. The underscore suffix chosen identifies the TUNE pick. The matches use G180 to W180, G to R, J to Q, D to M, RG and RGK to W180, RJ to RW, and RW to M.
- [Training trace](training.txt) reports step, loss, gradient norm and mean effective donor count. [Checksums](files.sha256) cover 12 prediction archives and four updated parameter files retained privately.
- [Pilot](pilot.py) uses the archived loader from the parent experiment. [Interaction patch](combo.patch) records the exact second pass on the four newly trained arms. [Scoring](score.py) aligns names and computes Pearson in float64. The final matched RW contrast is calculated separately in [contrast.py](contrast.py).
- For replay, stage the original FIT-only package in base, the parent experiment modules in code, and the eight baseline prediction archives in archives. Use the original CUDA environment with the generated RICO library first on the Python path. Run pilot.py, apply the interaction patch to a copy and run it with the temp argument. Scoring runs separately with labels under study/labels and the archives and output directories under quick. No assay files or model weights are in this repository folder.
