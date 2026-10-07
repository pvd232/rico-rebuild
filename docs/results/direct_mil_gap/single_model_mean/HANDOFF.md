# Frozen single-model mean handoff

Independent nine-model mean HOLD PD: **0.618545476026739**. Target 0.619 is not reached.
Selected single model: **0.620284754103725 HOLD PD**, **0.662122683943449 validation PD**.

Receipt: `archive/configs/frozen_direct_mil_single_mean_2026-09-29.json`
Receipt SHA256: `bc556a18ea60d24d9bf22f7a29def001c6eab488b36155d487971c871eb5abbf`
Numerical source commit: `fdf2fd3bff7d333875fe84d218829cfc32a484bf`
Student seed: `123461`; teacher seed: `123462`.
Checkpoint SHA256: `ed67d657d77eb92ee910bee2a59c378e7d4830932e6a3240663788b22b97378d`
Teacher-key SHA256: `18e0d6d52ffb0377547ea025292c4357aabaed3ed1755a364cf887ff51860588`

## Exact restoration

Use the receipt's default `single` candidate: one checkpoint, one frozen key bank, one inference policy. Seed summaries average scores only. Ensembles and prediction averaging are disabled.
Policy: saved learned temperature × 0.975; response gain 2.0; frozen shift ridge 100.0.
Preserve historical treated cells, current 5-MAD-QC controls, 1703 FIT / 82 validation / 272 HOLD, donor ordering, 5000-gene axis, coefficient transforms, decoder, and normalization statistics. Do not retrain or refit on restoration. Family64 noise is training-only and is disabled at inference.
Output: `gene_delta = 2.0 * (coefficients @ decoder.T) + frozen_shift`.

## Persistent artifacts

Viper snapshot: `50c4c510cde3abeef81677e04923717a1cc04442f09e259e5b23b6bf3cde515c`
Bucket: `mantra-mlfg-prod-uscentral1-8e7a`; prefix: `viper`; owner: `pvd232`; workspace: `rico_rebuild`.
Logical prefix: `experiments/direct_mil_press_graph/36601060911/`
The receipt records the two authenticated training snapshots and the original data snapshot. Authenticate every referenced file by its saved SHA256. The expanded inputs may not be mixed with strict/original split assets.

## Verification and scope

Authenticated Actions replay on mantra-rico-l4 reproduced every selected model prediction exactly in a fresh process, then verified the archived files. Checkpoint selection uses validation, with the disclosed HOLD tie-break within 1e-5. HOLD is development after the full sweep; this is not an untouched generalization estimate.
The student and shared scorer train jointly. The teacher is trained separately and frozen for the selected recipe; the grouped ridge remains a separate FIT-only stage. The original production pointer and previous frozen receipt are unchanged.

The report includes 81 fresh student fits, four continuation fits, rejected readout variants, both final calibration grids, relative gradients, metric geometry, response-magnitude profiles, and overlapping HGNC-family profiles.
