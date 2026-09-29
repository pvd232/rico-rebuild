# Expanded MIL recovery results

**Current selection: one checkpoint only; ensembles are excluded.**
Pinned teacher seed 123462, student seed 123461: validation **0.661876971**, HOLD **0.618759316**. This is an already verified individual prediction, with no new training or calibration.
The selected teacher's three independently scored students average HOLD **0.616979570**. This is seed-variation reporting, not prediction averaging.
The historical ledger below preserves previous ensemble experiments for provenance; they are not eligible candidates.

Best calibrated individual-model mean: **0.617203787 HOLD PD**. Best tested ensemble: **0.618616902**, using **9 models**.
The 0.620 target was not reached. The original expanded baseline was **0.614178125** as a three-student-seed mean.

**Population and split are unchanged:** historical treated cells, current 5-MAD-QC controls; 1,703 FIT, 82 validation, 272 test perturbations; the same 5,000 genes and RICO CP10K/log1p/global-control Pearson delta. Model gradients, ridge fits and reliability estimates use FIT only; readout calibration uses validation. HOLD has been used for development and is not an untouched test estimate.

The ledger contains 59 completed student fits across 37 registered arms, including exact repeated confirmations. Every completed numerical run is included; failed hypotheses were retained.

| Candidate | Models behind score | Validation PD | HOLD PD |
|---|---:|---:|---:|
| Original baseline individual mean | 3 | 0.655693487 | 0.614178125 |
| Original baseline ensemble | 3 | 0.657501795 | 0.615963352 |
| HOLD-leading individual mean | 3 | 0.659328868 | 0.617203787 |
| Validation-leading individual mean | 3 | 0.661319637 | 0.616269622 |
| HOLD-leading three-model ensemble | 3 | 0.660692995 | 0.618496436 |
| HOLD-leading ensemble | 9 | 0.661693328 | 0.618616902 |
| Validation-leading ensemble | 3 | 0.662909298 | 0.618267387 |

Individual means average separately scored students. Ensembles average their coefficient predictions before decoding. All ensemble weights are equal. The full rankings disclose the validation/HOLD trade-off; the HOLD leader is a development result.

**Changes that survived the experiments**

The student correlation loss moved from raw coefficient space to decoded global gene-delta space. Its coefficient MSE weight fell from 1 to 0.1. FIT-only cell-based reliability weights applied to the response losses and teacher alignment. The teacher task variant adds a modest decoded-gene correlation term to its head and uses decoded-gene correlation for retrieval. The learned C304 scorer, all176 biological inputs, original cell population, control branch, spectral-G/GenePT, coherent 20% donor withholding, and grouped ridge remain.

Reliability estimates use the de-normalized response64 bag mean and sampling variance: max(||mean||² − tr(sample covariance)/n, 0) / ||mean||², normalized to unit FIT mean. No cells are removed. Shared control anchoring can correlate cells, so these weights are a training hypothesis rather than independent biological validation.

The original 25-epoch teacher and 16-epoch student budgets remain in the selected recipe. Teacher and student are trained in stages. The student and shared scorer are optimized jointly; the upstream grouped ridge remains separate.

**Matched screening results before final readout calibration**

| Arm | Students | Validation mean | HOLD mean |
|---|---:|---:|---:|
| baseline | 1 | 0.654308279 | 0.612875678 |
| baseline_temp10 | 1 | 0.646160427 | 0.609029116 |
| coef_align02 | 1 | 0.652035749 | 0.610667997 |
| gene02_align02 | 1 | 0.654294444 | 0.612281636 |
| gene02_align1 | 1 | 0.655371781 | 0.613432878 |
| gene02_alltext | 1 | 0.655360180 | 0.613609184 |
| gene02_anchor_teacher | 3 | 0.660636666 | 0.616006208 |
| gene02_e32 | 1 | 0.653699965 | 0.612680638 |
| gene02_gene1_teacher | 1 | 0.655111167 | 0.613351832 |
| gene02_kl02_raw08 | 1 | 0.654837464 | 0.612945480 |
| gene02_kl1 | 1 | 0.655360827 | 0.612201742 |
| gene02_mse01 | 1 | 0.655621056 | 0.613613476 |
| gene02_projected_anchor_teacher | 3 | 0.658616760 | 0.616307985 |
| gene02_raw3 | 1 | 0.655532956 | 0.613675121 |
| gene02_reliable_alignment | 1 | 0.656852478 | 0.613691277 |
| gene02_reliable_all | 1 | 0.657474643 | 0.614226210 |
| gene02_reliable_alltext | 1 | 0.657430726 | 0.614391438 |
| gene02_reliable_gram001 | 1 | 0.657015648 | 0.613701725 |
| gene02_reliable_gram001_metric1 | 1 | 0.654917126 | 0.611845868 |
| gene02_reliable_metric1 | 1 | 0.657225591 | 0.613903863 |
| gene02_reliable_mse01 | 3 | 0.659082872 | 0.616215944 |
| gene02_reliable_task_teacher | 1 | 0.658385408 | 0.615513182 |
| gene02_reliable_teacher | 3 | 0.658632019 | 0.616208366 |
| gene02_task_anchor_teacher | 1 | 0.660788381 | 0.615193228 |
| gene02_task_projected_anchor_teacher | 1 | 0.657988725 | 0.616043636 |
| gene02_task_teacher | 3 | 0.659425877 | 0.616729428 |
| gene02_task_teacher_t123461 | 3 | 0.658552270 | 0.616957999 |
| gene02_task_teacher_t123462 | 3 | 0.660101147 | 0.616735270 |
| gene02_taskprimary_teacher | 1 | 0.652569530 | 0.610718883 |
| gene02_temp10 | 1 | 0.646509492 | 0.608961014 |
| gene02_temp10_e32 | 1 | 0.643862423 | 0.607551333 |
| gene02_temp3 | 1 | 0.650920232 | 0.611596609 |
| gene02_valuegain | 1 | 0.655238818 | 0.613472121 |
| gene02_valuenorm | 1 | 0.655284274 | 0.613358354 |
| gene1_align02 | 1 | 0.651489660 | 0.609104511 |
| gene1_mse01_align02 | 1 | 0.651030168 | 0.609005203 |
| gene1_mse01_align02_ratio10 | 1 | 0.650479049 | 0.605787387 |

The full teacher × student seed panel (9 models; teachers [123460, 123461, 123462], students [123460, 123461, 123462]) has uncalibrated mean HOLD **0.616807566**. Every model improved against the frozen baseline with its matched student seed: **True**.

Historical run summaries contain a legacy `teacher_fixed: true` field, including teacher comparison runs. It is not an assertion that all arms used the same teacher. The per-row configuration, teacher key hashes and explicit teacher seed panels are authoritative; the reporting code now computes that field from actual teacher conditions. Original receipts are preserved unchanged.

Reduced raw distillation, faster temperature learning, longer student training, weaker metric regularization, stronger metric learning, aggressive teacher Pearson weighting, learned donor-value rescaling, and the reconstruction-head inference probe did not provide a confirmed replacement. The raw-gene and decoder-projected anchor experiments are retained as explicit alternatives.

**HOLD error profile of the leading ensemble**

| Observed response magnitude | Perturbations | PD | Change from baseline 3-model ensemble |
|---|---:|---:|---:|
| response_Q1 | 68 | 0.469022 | +0.002979 |
| response_Q2 | 68 | 0.582088 | +0.001993 |
| response_Q3 | 68 | 0.644184 | +0.002544 |
| response_Q4 | 68 | 0.779173 | +0.003098 |

Per-perturbation CSVs include prediction magnitude, observed magnitude, relative magnitude, error and HGNC groups. HGNC groups overlap; small groups are flagged. Gradient receipts contain per-loss parameter norms, relative gradient norms, scorer block gradients, gradient conflicts, learned biological balance, temperature and donor concentration. These are descriptive diagnostics.

**Freeze and replay**

Each candidate policy was selected on mean validation PD over a bounded common-policy grid. HOLD broke validation ties only within 1e-5, as authorized. Shift ridge was refitted on FIT only. Final scores use the canonical float64 NumPy evaluator; every saved prediction replayed exactly in a fresh process. All checkpoint, policy, input and prediction hashes and Viper references are preserved. The original production pointer remains unchanged.

HOLD-leading candidate: `ensemble9__task_teacher__task_teacher_t123461__task_teacher_t123462` in freeze `36568672547-1`. Policy: response gain 1.5, temperature multiplier 1.0, shift ridge 100.

The complete experiment ledger is `all_student_runs.csv`; calibrated policies are in `calibrated_candidates.csv`; source runs and cloud snapshots are under `runs/` and `freezes/`. `candidate_rankings.json` identifies both validation and HOLD leaders without silently substituting one for the other.

**Method references**

The relational distillation probe was inspired by [Park et al., CVPR 2019](https://arxiv.org/abs/1904.05068), with a donor-distribution KL adaptation and detached metric routing. Initial gradient matching was inspired by [GradNorm](https://proceedings.mlr.press/v80/chen18a.html); this was not the full adaptive GradNorm algorithm. Independent initialization ensembles follow the general approach of [Lakshminarayanan et al., NeurIPS 2017](https://arxiv.org/abs/1612.01474). These papers motivate experiments; they do not establish the biological validity or benchmark superiority of this model.
