# Fading response-coordinate teacher anchor

Fresh F+C FiLM teachers, original spectral-G students and full learned metrics. Same measured FIT targets and fixed inputs as the previous stabilization panel. No old-predictor targets, ensembles, joint updates or extra teacher epochs.

Cross teacher seeds123460/123461 with student seeds123460/123461. Compare constant anchor weight1 against weight1 for teacher epochs1–5, followed by a linear decline to0.1 at epoch15. The schedule and teacher15 endpoint are fixed before this experiment.

Train all eight students through32 epochs with identical schedules:0.001 for1–8,0.0003 for9–16,0.0001 for17–32; metric rate is one tenth. Primary endpoint16 isolates the teacher schedule; secondary32 tests the same teacher comparison with longer student training. Save0/8/16/24/32, report every endpoint. No best-HOLD epoch selection; HOLD remains adaptive development data.

Require constant-anchor initial states and endpoints0/8/16 to reproduce the prior experiment. Freeze each teacher during student training. Replay all40 checkpoints in a fresh process and verify cloud artifact hashes. Frozen go-forward unchanged.
