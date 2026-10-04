# Rank-64 three-seed replication

A3 only, eight FIT passes per seed. Seed 123460 is reused; seeds 123461 and 123462 are fresh fits.

| Seed | TUNE PD | HOLD PD |
| --- | ---: | ---: |
| 123460 | 0.661507 | 0.620062 |
| 123461 | 0.664165 | 0.621364 |
| 123462 | 0.662057 | 0.620995 |
| Mean ± sample SD | 0.662576 ± 0.001403 | 0.620807 ± 0.000671 |

Two new fits used 345.2 seconds of training and 477.1 seconds in the two resident worker processes, including loading, preparation and prediction.

All three initializations and all eight training streams differ by seed. The scientific source, graph, upstream references, program basis and family grouping are fixed. TUNE checkpoint predictions were replayed before sealing HOLD predictions.

This measures predictor-seed variation on a development benchmark. A3 was chosen after the original HOLD evaluation. Other architectures were not replicated, so this result does not establish multi-seed superiority over the baseline. It is not the final raw-input training run.

The HOLD range is 0.620062–0.621364. Both new seeds exceeded the original seed's HOLD score, supporting repeatability of the rank-64 model's absolute performance across these three predictor seeds. This is descriptive seed replication, not a confidence interval on generalization or a paired multi-seed comparison against another architecture.

Execution completed successfully in **8 minutes 31 seconds** from workflow start through artifact completion. Retained new training consumed 345.2 seconds; the two resident worker processes together consumed 477.1 seconds. There were exactly 224 new retained training updates and two discarded integration-check updates. All saved TUNE predictions replayed bit-for-bit (maximum error 0), and the recorded source and upstream consistency checks passed.

[Successful execution and downloadable evidence](https://github.com/pvd232/rico-rebuild/actions/runs/36842660020). Source revision: `1fe140781b49cce2724c4013608fd0a2125bccab`. Evidence artifact: `rank64-multiseed-36842660020`, SHA256 `02ee05e5582b97655eb85e7c6e2dbedb5141c8d9e4298118b59707fb4e7dfd42`. The archive contains per-identity scores, predictions, training records, initialization checks and logs. Checkpoint weights remain in the seed-specific directories on the L4 runner.
