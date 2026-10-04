# Diagnostic-guided direct304 rate follow-up

Run36545885541 passed preflight, exact baseline training and checkpoint replay.
Direct304 uses interaction112: scorer-only permutation TV is0.364 at the0.1x
rate versus0.046 for the projected baseline, and interaction-column gradients
are nonzero. Both Family64 and interaction112 already have FIT per-coordinate
RMS1. No global clipping occurs, maximum gradient norm is about0.642, and the
new W is well conditioned. The0.1x rate moves W by only0.637 Frobenius from I304
(whose norm is17.436), versus0.262 at0.03x. The0.1x rate improves both TUNE and
HOLD relative to0.03x, but remains below baseline. These observations motivate
testing optimization speed; they do not prove it causes the performance gap.

Keep the requested full304 architecture, all losses and all fixed inputs.
Run exactly two further16-epoch students with W learning-rate multipliers0.3
and1.0, same seed and stochastic streams. Retain temperature0.1x, neutral Gram
regularization0.1/304, raw-cosine distillation and the existing student schedule.
Reuse the previously verified baseline comparator. Repeat the same diagnostics
and cold checkpoint replay. No new teacher, data normalization or H projection.

This follow-up is adaptive to the first run's FIT diagnostics and development
TUNE/HOLD results. Freeze the choice between these two rates by TUNE before
reading their HOLD outcomes; report all four304 rates and the original control.
No additional automatic sweep follows this bounded optimization check.
