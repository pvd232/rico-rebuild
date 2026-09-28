# Direct-MIL frozen go-forward model

User approved this freeze on 2026-09-28. The [authoritative pointer](../configs/direct_mil_go_forward.json) and [fresh recipe pointer](../configs/direct_mil_fresh_research_go_forward.json) both identify the [same frozen receipt](../configs/frozen_direct_mil_fresh_metric_rate003_2026-09-28.json).

Mean HOLD PearsonDelta is **0.5790831815888322**, across three teacher seeds crossed with two student seeds. Mean TUNE is **0.34911871712439285**. The fixed representative checkpoint, teacher 123460/student 123460 at student epoch 32, scores **0.5794729497141041 HOLD** and **0.34892060248113893 TUNE**. It was not chosen by best-seed selection. These are separate single-model runs; no predictions or weights are averaged.

## Locked recipe

- F+C FiLM teacher, original fixed response64 cell bags, 128D cell embeddings and four attention heads.
- Full 128D response-coordinate teacher anchor: weight 1 through epoch 5, then a linear fade to 0.1 at epoch 15. Teacher epoch 15 is frozen during student training.
- Original spectral-PPI G student trained for 32 epochs with full alignment, 20% random donor withholding across retrieval and graph inputs, and an exact training-only affine reconstruction decoder with ridge 0.01 and weight 0.1.
- Shared 192D learned metric, identity initialization, Gram penalty 0.1, matrix learning rate 0.03 times the student rate. Learned temperature starts at 0.115 and retains rate 0.1 times the student rate.
- Complete FIT donor memory and ordinary graph at inference. One active student; no auxiliary reconstruction decoder at inference, historical-predictor supervision, or ensembles.

Cell bootstrap is excluded: it improved half-bag consistency but lowered mean HOLD by 0.000595 in all four matched pairs. Upstream descriptors and FIT-derived preprocessing remain fixed; fresh training refers to the response-supervised teacher/student/metric stack.

## Receipt and evidence

Canonical checkpoint SHA256: `70a195e5b84ce3bfe62f7aa4f5846fc4aeeb06c26c990dba97a5ff0356201631`.

Executed completion/replay source: `10cb93d2243b01a015b4ad7dbb0551ba9353da03`. Cloud revision: `908651d3a3c43b6754d38d6d7960ebd9ba67f946197af3863edf7af58961f810`. Checkpoint: `experiments/direct_mil_varpro_episodic/36483787217-1/checkpoints/matrix_lr003_t123460_s123460_student32.pt`. Recovery provenance, every paired checkpoint, and the third-teacher source/snapshot are pinned in the receipt and linked reports.

The [nine-setting screen](METRIC_TUNING_2026-09-28.md) and [third-teacher confirmation](METRIC_RATE_CONFIRMATION_2026-09-28.md) show HOLD and TUNE improvement in all six matched pairs. All 200 saved checkpoints replayed exactly; all 997 cloud files were individually verified. Loss, gradient and geometry trajectories are archived with those reports.

HOLD remains adaptive development data. The six-pair mean is below 0.58. The old 0.580234 result used a different recipe and was a single-seed result; it is retained as [historical evidence](DIRECT_MIL_GO_FORWARD_HISTORY_THROUGH_2026-09-28.md), not the current go-forward model.

A subsequent [matched low-rank metric screen](METRIC_LOWRANK_2026-09-28.md) retained the same metric rate 0.03 and geometric penalty 0.1. Rank 8 and rank 16 changed four-pair mean HOLD by only +0.000027272 and +0.000020693, respectively, with mixed paired outcomes and slight mean TUNE declines. Neither met the declared confirmation gate. All 60 checkpoints replayed exactly; the locked full-matrix receipt and both pointers remain unchanged.

The subsequent [learning-rate and duration sweep](LOWRANK_OPTIMIZATION_CONFIRMATION_2026-09-28.md) tested rank 8/16, student-rate scales 0.5/1/2, metric-rate ratios 0.03/0.1/0.3, and endpoints 16/32/48/64. Fixed-finalist confirmation produced six-pair HOLD means of 0.579272052 (rank 8), 0.579235478 (rank 16), and 0.579261101 (full matrix extended to epoch 48), versus the locked 0.579083182. Every finalist won only 2/5 confirmation pairs; neither low-rank metric beat the tuned full matrix in confirmation mean. The single-pair screen high of 0.580241390 did not replicate as a consistent improvement. All 175 checkpoints replayed exactly. The locked recipe remains unchanged.
