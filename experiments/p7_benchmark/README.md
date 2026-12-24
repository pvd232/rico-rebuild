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

## Interrupted first attempt (2026-12-24)

The Toronto worker ran the selected driver through pass 11. The best observed
intermediate TUNE score was 0.6759734135930381 at pass 10; this is not a final
selected checkpoint or a HOLD result. The original local supervisor stopped.
When restarted through a different shell, its PATH did not contain gcloud:
`FileNotFoundError: [Errno 2] No such file or directory: 'gcloud'`.
The old controller released the worker in a `finally` block before verified
completion, deleting its boot disk. No compact evidence packet arrived.

The revised controller resolves the installed gcloud executable before monitoring.
Unknown state, local monitoring errors and incomplete evidence cannot authorize
release. Only confirmed terminal failure with retained logs or a complete,
digest-verified packet permit explicit release. The VP lease independently
bounds spending. Offline regression checks cover missing gcloud and ambiguous
worker state; no cloud resources are used in these tests.
