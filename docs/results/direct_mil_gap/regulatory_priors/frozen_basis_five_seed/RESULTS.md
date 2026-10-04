# Frozen 128/32: five-seed confirmation

HOLD Pearson delta: **0.620817 ± 0.001354** (arithmetic mean ± sample standard deviation across five seeds).

| Seed | TUNE-selected pass | TUNE | HOLD |
|---|---:|---:|---:|
| 123460 | 8 | 0.662043 | 0.621907 |
| 123461 | 6 | 0.663354 | 0.621764 |
| 123462 | 5 | 0.661983 | 0.618974 |
| 123463 | 7 | 0.661075 | 0.621676 |
| 123464 | 6 | 0.663060 | 0.619764 |

HOLD range: 0.618974–0.621907. The t-based 95% interval for the mean across seeds is [0.619136, 0.622498]. This interval describes seed variation only; it does not cover perturbation sampling uncertainty or prior model selection.

The frozen 128-dimensional response basis with a learned rank-32 activity composition reproduces approximately 0.621 HOLD across seeds. The canonical result of 0.621907 was at the top of this five-seed range; the mean is the appropriate headline. This experiment estimates robustness of the frozen recipe. It contains no matched five-seed learned-basis or 210/64 comparison, so it cannot establish a statistically supported advantage over either.

Each new seed used a fresh teacher trained for 25 epochs, a fresh predictor, and eight alternating predictor/teacher passes. Each checkpoint was selected independently by highest TUNE score within those eight passes. The canonical seed 123460 was reused from the completed frozen-basis probe; four new seeds added 32 predictor passes. There is no ensemble or best-seed selection.

The FIT-derived response basis, main/control Family64, and deterministic preprocessing were shared and fixed. The activity composition and predictor learned during training; teacher keys continued adapting. Model and teacher initialization, batches, and hiding varied by seed. The original fixed dropout seed schedule was retained. All five selected predictions were sealed before this HOLD scoring, and initialization, basis, family, prediction, and checkpoint checks passed.

HOLD has already been used for development. These are development-set robustness results, not an untouched final test. The training pipeline retains FIT-derived preprocessing and alternating updates; this run is not a new end-to-end rebuild from raw inputs.

Training took **14m44s** in one resident process; scoring took seven seconds. Total Actions job time was 15m01s. Metadata and predictions were uploaded before the shutdown command succeeded at 12:12:39 UTC on 2026-10-02, scheduling shutdown for 12:13:39 UTC.

Direct SSH through Google Cloud IAP was established from the execution environment. The experiment host was `mantra-rico-l4` in `us-east1-d`, project `mantra-477901`, runner label `rico-l4`. The supplied Mac config addressed a different host, `mantra-rico-l4-regular-2` in `us-east4-a`; that host was running while the experiment host was stopped. Starting the experiment host and its existing runner resolved the queue.

[Successful workflow run](https://github.com/pvd232/rico-rebuild/actions/runs/37000113937)

Source revision: `af6fe9b00fe00273eb4e01048f76aa5c3fc6919b`. Method hash: `16dfb67d2e38acf7c74a69be56cb3cec50c2e764ac417231f7a5fc3d851d7256`.

Uploaded artifacts: metadata `11224739993`; predictions `11225666454`. Full-precision scores, protocol, hashes, and per-pass records accompany this report.

Google Cloud subsequently confirmed `TERMINATED`, with `lastStopTimestamp` 2026-10-02T12:14:50.710Z. The separate `mantra-rico-l4-regular-2` instance was not used by this run and was not stopped by this workflow.
