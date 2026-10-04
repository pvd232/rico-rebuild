# All-cell teacher and cell augmentation results

The recommended experimental recipe uses every eligible FIT cell for teacher training and final keys, normalization moments, and measurement-reliability estimation. Its canonical three-student-seed mean HOLD PD is **0.618398052**, versus **0.618483080** for the fixed-bag baseline (difference **-0.000085029**). The full-cell arm removes the 192-cell cutoff throughout this teacher stage. The experiment does not establish a positive predictive lift or statistical equivalence.

The fixed normalization/reliability runs were experimental controls to isolate the cell-set change. They are not requirements of the recommended recipe. The inherited response basis, donor coefficients and matched-control transport are unchanged; no cells outside the authoritative FIT population enter training.

## Matched canonical scores

Teacher seed 123460; student seeds 123460/123461/123462. These are averages of three independent model scores, never averaged predictions. Readout fixed at saved temperature ×0.975, response gain 2, shift ridge 100. Teacher/student budgets 25/16 epochs; no calibration or epoch selection in this experiment.

| Recipe | Mean TUNE | Mean HOLD | HOLD difference |
|---|---:|---:|---:|
| Original fixed 192 | 0.660504993 | 0.618483080 | +0.000000000 |
| Existing teacher; all-cell final keys | 0.660513950 | 0.618590532 | +0.000107451 |
| Resampled 192; frozen statistics | 0.660336780 | 0.618453390 | -0.000029691 |
| All-cell teacher; frozen statistics | 0.660177199 | 0.618410481 | -0.000072599 |
| All cells, normalization and reliability | 0.660114983 | 0.618398052 | -0.000085029 |
| Resampled 192; all-cell statistics | 0.660303582 | 0.618407677 | -0.000075404 |

The existing teacher with all-cell final keys gives the highest mean in this comparison, improving all three student seeds by 0.000093–0.000125. Its original teacher training still used fixed bags. To meet the goal of removing the arbitrary training cutoff, prefer the fully uncapped recipe despite its tiny lower observed mean. Resampling with all-cell statistics is only +0.000009625 above full-cell training; it adds no established predictive advantage.

| Student seed | Fixed 192 HOLD | Fully uncapped HOLD | Resampled/all-statistics HOLD |
|---|---:|---:|---:|
| 123460 | 0.617165243 | 0.616902136 | 0.616869937 |
| 123461 | 0.619694849 | 0.619730406 | 0.619732317 |
| 123462 | 0.618589149 | 0.618561613 | 0.618620776 |

The three-seed confirmation varies student initialization with one teacher per recipe. It does not test variation across teacher seeds. HOLD has already been used for development. The >=0.619 mean aspiration is not reached by these arms. The experimental branch leaves production pointers unchanged.

## Population and implementation

- Historical treated cells with current 5-MAD-QC controls; expanded split 1703 FIT / 82 validation / 272 HOLD, 5000 evaluation genes; RICO CP10K/log1p/global-control Pearson delta.
- 239844 FIT response cells versus 204245 in the original bags: 35599 additional cells. Median 118 and maximum 1996 cells per perturbation. No validation or HOLD response cells enter the teacher cache.
- All-cell attention sees the full perturbation bag. Adaptive batching separates perturbations without dividing the cell context within one perturbation. Loss accumulation preserves equal perturbation weighting and the original optimizer batch size.
- Fresh full-cell training uses every eligible cell each epoch. Rotating random-permutation 192-cell views contain no duplicates within a view and cover all cells by epoch 11. Final teacher keys use all cells once; there is no subset prediction averaging. For bags of 192 or fewer cells, resampling uses the full bag.
- The full-statistics follow-up fits cell normalization and reliability from all FIT cells. Reliability uses the same signal/noise estimator with the actual population N, cell mean and sample covariance. Normalized reliability weights have mean one. Average absolute raw reliability change from the capped estimate is 0.005255942.
- Frozen full176 biological input, full240 FiLM teacher conditioning, response64 cell inputs, 210D donor values, graph/GenePT, C304 learned scoring, grouped ridge, Family64 noise 0.6 and coherent 20% donor withholding are retained.

The response64 coordinate basis and perturbation-level centering/scaling are unchanged. The old cell normalizer is inverted to recover the cached coordinates before fitting moments across all FIT cells. Float32 cache rounding is retained; this is not a new response-frame or control-model fit.

## Diagnostics

Every original capped cell input and ID reproduced exactly during cache construction. All 18 student predictions and six teacher-key banks passed fresh-process replay with maximum error zero. The three fixed-bag student predictions also exactly reproduced the prior freeze. SHA256 verification and Viper publication succeeded for all runs.

Dense versus accumulated teacher gradients differed by only 1.88e-7 relative error in the frozen-statistics arms and 1.95e-7 in the all-statistics arms. Teacher gradients remained finite; maximum pre-clip norms were 0.70433 (fully uncapped) and 0.68934 (resampled/all-statistics), below the clip threshold 5. Relative gradient norms, parameter norms, updates and student metric geometry are recorded. Alignment continues to train the student/graph with zero metric gradients by design; retrieval and gene-correlation losses train the learned metric. Diagnostic teacher batches vary in size with attention memory, so cross-arm raw gradient magnitudes are not controlled comparisons.

The fully uncapped teacher improves all-cell direct-head FIT gene PD from 0.545559 to 0.548577. Resampling/all-statistics increases disjoint-half key agreement from 0.744375 to 0.747888, whereas fully uncapped training gives 0.740818. These are FIT descriptions, not held-out proof or independent biological replication; halves share control anchoring. Better teacher reconstruction or subset agreement did not yield a downstream PD gain.

Fully uncapped HOLD differences by true response-magnitude quartile (68 perturbations each):

| Quartile | Mean paired PD difference |
|---|---:|
| response_Q1 | +0.000204155 |
| response_Q2 | -0.000051059 |
| response_Q3 | -0.000280060 |
| response_Q4 | -0.000213151 |

The weakest-response quarter improves slightly; the upper two quarters decline slightly. Among HGNC groups with at least 10 HOLD perturbations, the largest decreases are spliceosomal P complex (-0.001964, n=10) and C complex (-0.001562, n=11). The groups overlap, are small, and these exploratory results do not establish a biological mechanism. All group profiles, per-perturbation predictions and magnitudes are archived.

## Reproduction and receipts

Source for the full-population experiment: `1035c80192132ba24a847015faccf412027facf0`. Run the committed workflow with `--full-cell-statistics --arms mean_cells_all mean_cells_resample192 --seeds 123460 123461 123462`; its separate verify phase restores teacher/student checkpoints and checks exact predictions. The workflow is manual after publication of this report.

| Run | Purpose | Verified Viper revision |
|---|---|---|
| [36624919769](https://github.com/pvd232/rico-rebuild/actions/runs/36624919769) | All-cell cache and original-input replay | `08ab686b1f3f6f259a09704b92e80117b6f8c5ab215b6d7b42760dc2d9c60509` |
| [36625511922](https://github.com/pvd232/rico-rebuild/actions/runs/36625511922) | Four-arm first-seed screen | `e399ae815fdcb3353345dbad3032b431e3cb61cf036a0ba118c293328199858b` |
| [36626177102](https://github.com/pvd232/rico-rebuild/actions/runs/36626177102) | Other two canonical student seeds | `fdcf86c79aef3c3d3f39a97dbb5402f294d7d69d57a47521e4da61e4976d3756` |
| [36626449586](https://github.com/pvd232/rico-rebuild/actions/runs/36626449586) | All-cell statistics, both teachers, all three students | `490d384ae41623a5e9b2a9f8ff02bb5b9f8a791b3c28d32c773982fc1a75b2b9` |

Viper: bucket `mantra-mlfg-prod-uscentral1-8e7a`, prefix `viper`, owner `pvd232`, workspace `rico_rebuild`. Runtime directories: `/home/machina/rico-controlstate-stopping-experiment/direct_mil_cell_augmentation/<run>-1`. The all-cell cache SHA256 is `ac95ca8ef6d90a3b1f985932bb3a94ef9c35c55451bda7a940a85afa0abbc63a`.

[summary.json](../../../../archive/reports/direct_mil_gap/cell_augmentation/summary.json) contains checkpoint/prediction hashes, paired scores, gradient ratios, teacher diagnostics, and group summaries. `tools/direct_mil_cell_report.py` regenerates this summary from the three receipt directories; `--full-details` retains all small HGNC groups and full gradient records. Detailed norm/gradient logs and model assets are in the Viper snapshots.

The existing 192-cell control remains in the experiment code to reproduce the comparison. The recommended arm uses `mean_cells_all` with `--full-cell-statistics`; it has no fixed 192-cell restriction in training, final teacher keys, normalization or reliability.
