# Low-rank optimization sweep

User authorized sweeping student learning rate, metric rate and epochs after the rank8/rank16 trial. Keep the effective-W Gram penalty0.1 and every other model/loss setting from the frozen fresh recipe. Never use old-predictor outputs as training targets or ensemble predictions.

## Screen

A full factorial of ranks8/16, student-rate scales0.5/1/2, and metric-rate ratios0.03/0.1/0.3:18 trajectories. Add three full-matrix controls with student scales0.5/1/2 and the locked metric ratio0.03. All21 use the same fresh teacher123460 and fresh student123460 initialization, epoch order and donor-mask streams. Train to64; evaluate/save0/16/32/48/64, giving105 checkpoints and84 scored nonzero endpoints.

Student schedule is its scale times [1e-3 for epochs1-8,3e-4 for9-16,1e-4 for17-64]. Matrix/factor learning rate is its ratio times the scaled student rate. Temperature retains absolute schedule [1e-4,3e-5,1e-5] on the same epoch boundaries, independently of student scale. The metric rate is a ratio, not an absolute rate. Both U/V receive it, with zero factor decay. No rank-dependent alpha or penalty rescaling.

W=I+UV^T, zero U, orthonormal V, nested private-generator rank8/rank16 initialization, full192 representation, penalty0.1*||W^T W-I||_F^2/192. Full matrix starts at I. Teacher15 with full fading anchor, fixed response64 bags, F+C FiLM, spectral-PPI G, full student alignment, donor withholding20%, reconstruction ridge0.01/weight0.1 all remain fixed. Fresh means the teacher/student/metric stack; deterministic FIT-derived upstream descriptors/preprocessing stay fixed.

## Confirmation, fixed before its run

Select one highest-HOLD (setting, epoch) per low rank and the highest-HOLD full-matrix control. Ties prefer earlier epoch then lexical setting name. Selection uses only the screen pair and endpoints16/32/48/64. Always confirm these three finalists, with the locked full-matrix epoch32 reference, on the five remaining pairs from teachers123460/123461/123462 crossed with students123460/123461. Reuse identical configurations when finalists share one trajectory. Each confirmation trajectory runs to the greatest required endpoint, at least32, with saved prefix of0/16/32/48/64. Do not reselect epochs on confirmation scores.

Report the one-pair screen, five-pair confirmation and pooled six-pair results separately. Report HOLD and TUNE, every seed, changes against locked epoch32, and against the tuned full-matrix finalist. A credible low-rank improvement should have positive confirmation mean and at least4/5 positive confirmation pairs; show failures rather than silently choose another endpoint. No automatic promotion. HOLD remains adaptive development data, and seed confirmation is not an independent perturbation test set.

## Verification and diagnostics

Reproduce the locked full matrix and original low-rank rate0.03/unit-student endpoints at0/16/32 where prior receipts exist. Parity values are checked after training, never optimized against. Identical initialization/first update and the frozen teacher contract are checked before screening. Log all losses and shared-student/metric gradients each epoch, W spectrum/deviation, factor norms, effective matrix-step size, temperature, donor concentration and clipping. Every checkpoint receives independent-process prediction, key, loss, readout and metric-diagnostic replay.

L4 regular-2 has only2.7GB boot-disk free, but25GB unused shared memory and49GB available RAM. New output goes into an isolated /dev/shm/rico-metric-lowrank-sweep/<run-attempt> directory; no existing data/checkpoint is removed. All output files must be published to persistent ViperCloud and individually hash-verified before completion, then receipts/logs exported to the repository. Estimated screen output is below3GB; memory margin is ample. Runs are sequential short phases, not a large seed-by-grid job.
