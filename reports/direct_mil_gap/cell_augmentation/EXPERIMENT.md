# Teacher cell population and augmentation

Start from the single-model mean freeze at `8a0ffb781043d19fad7c1163a55396056663c994`.
Canonical comparison: teacher seed 123460; student seeds 123460/123461/123462. Initial screen uses only student 123460, then meaningful comparisons reuse the same teachers for the other two students.

The authoritative historical-treated/current-5-MAD-control population, 1703/82/272 membership, full176 biology, full240 FiLM, response64 teacher cells, 210-dimensional donor values, grouped ridge, graph/GenePT, learned C304 metric, Family64 noise .6, and all response targets remain fixed. No ensembles or prediction averaging.

## Arms

| Arm | Teacher training | Final teacher keys |
|---|---|---|
| fixed192 | Reuse exact frozen teacher | Original fixed bags |
| fixed_train_all_keys | Reuse that same teacher | All cells |
| resample192 | Fresh 25-epoch teacher, rotating random cell windows | All cells |
| all | Fresh 25-epoch teacher, full bags | All cells |

The augmentation changes which real FIT cells appear in each training view. A fresh permutation per sampling cycle produces uniform inclusion in expectation. Windows contain no duplicate cells and cover the entire perturbation within `ceil(N/192)` epochs; window overlap at the cycle boundary is logged through per-cell exposure counts. For N≤192, every cell appears every epoch. This is cell-set augmentation, not artificial gene-expression noise. The 192 limit becomes a training compute budget, not a permanent population cutoff. Self-attention on sampled bags is not an unbiased estimator of full-bag attention; the all-cell arm tests that distinction.

All-cell attention is exact within each perturbation. Adaptive batching splits perturbations, never a perturbation's attention context. Microbatch losses are multiplied by their perturbation count / optimizer batch count before backward; clipping and optimizer updates happen once per original 128-perturbation batch. Dense/accumulated gradient parity must pass. The 25-epoch teacher budget and 16-epoch student loop remain unchanged.

Original normalization is retained to isolate the population/sampling change; previous old-model normalization probes found only tiny effects. Baseline response-derived reliability weights are also held fixed. Donor responses are not replaced with sampled-bag means. The gene-space teacher objective and measured-response anchor are unchanged. Resampled/all-cell teachers refresh their detached donor-key bank on all cells each epoch.

## Evidence and gates

The prepared cache contains all 239844 FIT cells versus 204245 originally sampled cells, adding 35599. Maximum bag size is 1996. Every original input value and original cell ID replays exactly. Normalization, donor/gene axes, controls and response basis are unchanged. No validation/HOLD cells enter the cache.

Readout is fixed at saved temperature ×0.975, response gain 2, shift ridge 100. HOLD is reported for every arm and remains a development set. The original fixed192 student's calibrated prediction must exactly reproduce the previous frozen prediction.

Record loss-specific teacher and student gradient norms, parameter norms and relative norms; teacher reconstruction and retrieval PD; disjoint-subset key agreement and cross-subset retrieval; all-cell versus original-bag key sensitivity; per-cell training coverage; per-perturbation response magnitude and HGNC-family error profiles. Disjoint subsets share the frozen matched-control anchor, so their consistency is a descriptive diagnostic rather than independent biological replication.

## Code review

- No held-out cells, target refits, response-frame refits or donor-order changes.
- Padding has an explicit mask; batches only contain valid cells from their perturbation.
- Per-cell selections have no duplicate IDs within a bag; coverage checked at cycle boundaries and after training.
- All-cell inference produces one embedding per perturbation in one full attention pass, without averaging subset predictions or model checkpoints.
- Baseline student code is reused, including coherent donor withholding and Family64 noise.
- Fresh-process replay and SHA256-verified Viper publication are required before reporting a frozen result.

Initial export: https://github.com/pvd232/rico-rebuild/actions/runs/36624919769.
Cache snapshot: `08ab686b1f3f6f259a09704b92e80117b6f8c5ab215b6d7b42760dc2d9c60509`.
Cache file SHA256: `ac95ca8ef6d90a3b1f985932bb3a94ef9c35c55451bda7a940a85afa0abbc63a`.

## Full-population statistics follow-up

After the four-arm canonical comparison, test all-cell and resampled teachers with normalization moments and measurement-reliability estimates recomputed from every FIT cell. This removes the two remaining uses of the capped sample in this stage. The response basis, matched-control anchoring, donor values, biological inputs and response targets remain frozen. The all-cell cache is expressed in the prior normalizer; invert that affine transform before computing the all-cell moments, then save the new moments. The reliability formula is unchanged, with the complete within-perturbation mean, covariance and actual N substituted for the capped bag statistics.

This is an explicit preprocessing follow-up, not part of the isolated first comparison. It changes normalization and reliability together and cannot attribute their separate contributions. Both teachers use seed 123460 and each trains students 123460/123461/123462. Readout remains fixed; no calibration sweep. The full-statistics run records the capped reliability estimates only as a diagnostic reference and uses the all-cell weights for training.
