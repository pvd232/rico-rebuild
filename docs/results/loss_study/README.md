# Loss-study evidence and reporting

This directory contains the fixed-budget study's original compact receipts, TUNE-only decisions, and derived diagnostics. The formal definitions and numerical gates are in `../direct_mil_loss_contract_2026-09-25.md`; chronological decisions are in `../direct_mil_loss_journal_2026-09-25.md`. Original full model checkpoints are stored at each run's verified Viper cloud snapshot, not in Git. The archived failed intervention experiment is not reclassified by this study.

## Run evidence

Each completed run directory retains the original policy, 65 scalar states, four full gradient-trace files, four checkpoint summaries, TUNE freeze, numerical and fresh-process replay receipts, post-freeze HOLD result, paired HOLD row scores, manifest, and cloud publication receipt. JSON bytes and row-score NPZ bytes are checked against the original manifest. The baseline is `123460_baseline`; candidate A is `123460_A`; candidate B uses `123460_B` when complete. Seed 123461 directories exist only if the registered +0.003 TUNE criterion authorizes confirmation.

`first_seed_decision.json` is the immutable three-fit TUNE comparison. It records both candidate effects, the selected candidate, and whether the second seed is authorized; selecting the better candidate does not by itself mean it beats the baseline. `confirmation_decision.json` is produced only for the authorized matched second-seed pair. `decision.schema.json` documents these reporting receipts; the original runtime outputs use `../direct_mil_loss_report.schema.json`. The decision controller deliberately does not open HOLD score files.

## Derived tables

`diagnostics/scalar_curves.csv` has one row per completed state and FIT/TUNE split. In every table, `run_id` identifies the execution that finalized the completed fit; `observation_run_id` and `observation_workflow_sha` retain the execution and workflow revision that actually produced that row. For resumed B, early rows therefore retain the original execution instead of being relabeled as recovery measurements. `123460_B/resume_provenance.json` separately identifies the exact original checked-out training revision; `source_commit` retains the workflow revision of the finalizing execution, which differs from the checked-out training revision during recovery; source/input file hashes remain the authoritative matched-code evidence. `raw_*` values are unweighted terms; `weighted_*` values include the actual functional-form multipliers. `total` is the full optimized FIT objective, whereas `response_subtotal` excludes teacher identity. Unavailable TUNE teacher and full-total entries remain empty, corresponding to JSON null. `gene_PearsonDelta` includes the frozen correction. All these observations are after the named update; step 0 is before training. Both coefficient and projected-gene correlation observations remain available even when only one enters the optimized objective.

`diagnostics/optimizer_updates.csv` has one row for each of the 64 completed FIT updates. Its loss and gradient values describe the state before that update; its parameter-displacement norms describe the actual resulting AdamW step. `clip_multiplier`, gradient norms before/after clipping, and parameter-update norms are distinct measurements. Group-norm columns preserve the original block partition. Adam moments and decoupled weight decay are not extra displayed loss terms, and these displacements are not decomposed into fictitious independent per-loss AdamW steps.

`diagnostics/gradient_checkpoints.csv` has one row for each recorded split/state: FIT 0/8/32/64 and TUNE 0/64. For weighted parameter gradients g_M, g_C (or g_G), and g_I, the response norm is ||g_M+g_C||, reconstructed from the recorded norms and cross-dot product. The teacher/response ratio is ||g_I||/||g_M+g_C||. Teacher/response cosine measures their signed angular agreement. `teacher_projection_share` is g_I dot g_joint / ||g_joint||²; it is not a fraction of predictive performance or an AdamW update share. `*_vs_PD_loss_cosine` compares a gradient with the derivative of 1 minus global gene PD on the **same split and state**. It is not a FIT-to-TUNE gradient comparison. Undefined ratios are null; absent TUNE teacher quantities are not invented.

`diagnostics/parameter_gradients.csv` retains every recorded parameter/term row, with tensor name, scalar count, connectivity, number of nonzero entries, raw norm and RMS, weighted norm, dot product with the joint gradient, and signed projection share. Nonzero tensor reach does not imply every scalar coordinate is nonzero. The original trace JSON retains pairwise cosines, query/donor-role accounting, block summaries, and composition residuals not flattened into this table.

`diagnostics/observations.json` groups selected checkpoint metrics and their original replay/cloud receipts, the same gradient-checkpoint summaries, and descriptive paired HOLD comparisons. Each HOLD comparison resamples the 273 aligned per-perturbation score differences 10,000 times with NumPy generator seed 20260925 and reports the 2.5th/97.5th percentile interval. It excludes seed and checkpoint-selection uncertainty and does not convert this previously observed development split into an independent test set. No HOLD comparison authorizes a candidate or another fit.

## Figures and interpretation

PD learning curves show all 65 measured states, but markers identify the actual TUNE selection from the predeclared updates 8, 16, 32 and 64. An earlier logged maximum is not retroactively made an eligible checkpoint. Weighted-loss plots include the valid FIT total as a dashed curve and use a logarithmic value axis and must not be mistaken for gradient magnitudes. Each variant's response-loss plot compares its own active response subtotal on FIT and TUNE; projected-gene correlation and coefficient correlation are different functions, so their absolute totals are not directly interchangeable. Gradient-ratio, per-term weighted-gradient-norm, and per-term same-state PD-alignment figures show only the four measured FIT states, without interpolated or smoothed trajectories. Norm plots are logarithmic; gradient-cosine plots span -1 to +1. The joint curve is included in the PD-alignment plots. No undefined cosine is rendered as a measured zero. Every chart occupies its own figure.

FIT PD includes an in-sample fitted correction and is diagnostic only. Lower FIT loss or higher FIT PD alone does not establish transfer. The teacher and response decoder are frozen; this audit covers the trainable encoder/readout/student retrieval graph, not the historical training used to produce the pinned upstream artifacts. Fixed graph covariates include TUNE/HOLD nodes without their response labels, so this is transductive with respect to those unlabeled covariates. A passing componentwise gradient gate is not a universal sensitivity guarantee: the recorded donor-omission diagnostic limitation remains in the review and journal.

## Reproduce the read-only exports

From the repository root, activate the existing scientific environment. No training is performed by these commands:

```bash
python -m tools.direct_mil_loss_study_export \
  --runs archive/reports/loss_study/123460_baseline \
         archive/reports/loss_study/123460_A \
         archive/reports/loss_study/123460_B \
  --out archive/reports/loss_study/diagnostics
python -m pytest -q tests/test_direct_mil_loss_study_decision.py \
  tests/test_direct_mil_loss_study_export.py
```

For an authorized second-seed pair, append both completed seed-123461 run directories to `--runs`; do not combine unpaired seeds or use HOLD to choose them. The publisher transfers the completed private report from its exact Git revision and performs no model training. `publication_source.txt` in the downloaded report artifact identifies that revision. The full run receipts remain the authoritative observations; CSV and figures are reproducible views of them.
