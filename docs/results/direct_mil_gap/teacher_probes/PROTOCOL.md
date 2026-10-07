# Targeted teacher-input probes, 2026-09-29

Pinned baseline: `archive/configs/frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json` at `120b508c5da2dce50053b09b8682786ec2db8748`. Mean HOLD0.5890486098; canonical seed123460 HOLD0.5895896177. HOLD is explicitly a development-selection metric. FIT alone fits parameters. TUNE provides a broad consistency check; no FIT+TUNE refit.

Fixed: restored202537 FIT treated cells;10576 current controls; unchanged shared biological identity176, response210 encoder/decoder/targets, all1427 donors, control predictor and gene shift. Teacher25 and student16, student LR0.001 and metric LR0.003, student scorerT0.2/family4. No repeated checkpoint/scorer/distillation/decay sweeps. Shared teacher seed123460; confirm promising arms with paired student seeds123460/61/62.

First reproduce saved predictions for all three baseline seeds. Rebuild the exact existing64-D bags while retaining separately encoded, direct210-D residuals for all FIT cells. Require bit-exact original64 bags and teacher-training/student-training parity for the instrumented baseline. Additional210 dimensions are never reconstructed from64-D bags.

Before experiments, report FIT response magnitudes for restored/retained cells, distribution of cell counts, bag-mean error and restored-cell representation, attention effective-cell counts/top1/restored mass, and frozen teacher-key changes across three alternate uniform and three proportional stratified bags. Report discarded-direction energy and split-half reproducibility descriptively; these do not classify cells as technical noise or biological signal.

Canonical one-factor arms:

1. Eight within-perturbation magnitude strata; sample proportional integer quotas uniformly without replacement, total capped192. Keep the baseline valid-FIT-cell normalizer fixed to isolate sampling.
2. Direct210-D cell inputs, same deterministic sampled IDs, valid sampled FIT normalization. Map the original64-D first-layer weights and bias through the projection and both affine normalizers. Every other tensor is identically initialized; newly accessible complement directions start with zero functional weight and can learn. Verify initial first-layer agreement numerically.
3. Replace only standardized head coefficient MSE with2*Huber(delta1), preserving MSE local curvature. Keep gene MSE, retrieval MSE and0.2 retrieval correlation unchanged. Log independent losses and their parameter-gradient norms at epochs1/25.

After the original probes, user requests lifting the cap. Compare384 and all available FIT cells using the baseline64-D representation and fixed baseline normalization first. Preserve perturbation minibatches and optimizer update count; trim padding to each batch's largest bag. Inspect the count distribution before dispatching this stage.

Promising canonical arms receive all3 student seeds. Combine only separately supported changes. A replacement requires higher paired3-seed mean HOLD, a broad meanTUNE floor at baseline minus0.0015, exact frozen baseline replay and fresh-process replay of every new teacher key and prediction. Publish checkpoints, predictions, diagnostics, code hashes and Viper references. Report every completed arm's HOLD including negative results.

Execution: Desktop Commander Mac checkout and `gh`; GitHub Actions on idle `mantra-rico-l4`, labels `[self-hosted,linux,x64,rico-l4]`. No local numerical training. The VM was running but the runner's broker connection was stale; restarting the idle listener restored online status. Existing raw atlases and frozen artifacts are present.

Code review before dispatch: preserve original64 projection operation order in the optional210 capture path; keep FIT target normalization distinct from cell-input normalization; same proportional bag counts; no replacement sampling or extreme oversampling; shared identity and scoring untouched; instrumented teacher must match pinned25-epoch state tensor-for-tensor before any experimental arm is accepted. Baseline and arm predictions are replayed in separate processes.
