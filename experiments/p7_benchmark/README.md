# P7 adaptive checkpoint benchmark

The architecture and seed (123465) are fixed from the previously checked-in
P7 selection. The original driver and process graph are hash-pinned in
`trial.json`. The benchmark retains the previously validated level-5
optimized runtime and P7 recipe; only epoch selection and unnecessary copies
of selected checkpoints change.

The selection metric is reliability-adjusted Pearson delta on TUNE. Each
strict improvement is accepted, with the first occurrence winning a tie.
A minimum of eight student passes and five consecutive passes without
improvement determine early stopping; 32 passes are the declared budget,
not the selected epoch. The selected checkpoint and training record are
hashed before the worker generates HOLD predictions. The worker receives
no HOLD targets. The selected checkpoint stays on remote storage; the Mac
collects only receipt-bound predictions and compact diagnostics. Native
VIPER check-in independently scores historical fixed TUNE and HOLD targets.

The requested independent FIT-fold benchmark is not implemented by masking
only the student loss. The existing prepared response basis, response memory,
teacher and graph/proxy geometry use all 1,703 FIT perturbations; response
supervised initialization also uses every FIT row. A valid fold must rebuild
each response-dependent input and freeze its held-out perturbation identities
before fitting. No conditional diagnostic is reported as independent
fold-validation.
