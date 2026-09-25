# AlphaGenome context comparison: accelerated extraction and executable training

The production single-checkpoint Hopfield is untouched. Only the original
`mantra-rico-l4` is authorized. No prediction ensembles are introduced.

## Data and transport
The previous three-hour estimate extrapolated the old downloader, not an inherent
cost. A matched 24-window sample (262,556,786 compressed bytes) took 120.956 seconds
with the original four-worker transport, 13.246 seconds with pooled connections
and 12 workers, and 34.902 seconds with 24 workers. Every source chunk passed its
identity check, and feature arrays were exactly equal across implementations.
This is a short timing sample, not a promised sustained speedup.

Extraction now runs independently as a CPU/network process on the original VM,
without waiting for the GitHub GPU queue. It reused 100 already verified windows.
At 20:26:38 UTC, 3,948 of 4,940 source-window receipts were present (79.92%).
The complete bank had not yet been assembled or published. Raw source revision,
coordinates, track aggregation, masks and FIT-only PCA definition are unchanged.

A subsequent throughput stall exposed the old future loop's failure reporting:
completed files continued accumulating while its main progress line stopped at
1,650. The source resolver advertised 5,000 requests per 300-second window. The
rate-aware transport caps itself at 14 requests/second and honors server reset
headers. A follow-on driver waits for the existing writer to exit, then retries
missing windows without concurrent writes or discarding completed results.
An initially missing window (1668) passed independent re-extraction. No incomplete
bank is admitted to the paired experiment. Earlier transport provenance is retained.

## Implementation completed while extraction runs
The paired dataset adapter and trainer are implemented, not just planned. Eleven
configurations across three fixed seeds yield 33 fits: incumbent, MLP/union-graph
AG-off controls, and TF-only/multimodal comparisons with AG exposed on perturbation
nodes versus all covered graph nodes. Each pair uses the same query features,
weights at initialization, preprocessing, graph, objective and retrieval policy.
The no-graph pair provides an invariance control for unintended scope effects.

New identities start at the recovered clean identity using a zero-initialized
identity residual. This is one model with one donor readout, not averaged models.
FIT trains the incumbent KL plus the declared FIT-only identity-drift penalty;
TUNE selects checkpoints and configurations; HOLD is scored after selections.
This is a matched continuation experiment, not a scratch-replacement comparison.

## Numerical verification
Ordered CSR reductions alone did not make the mixed-precision path bitwise
reproducible (preflight 36184847381 failed). New paired models now use full FP32
throughout and deterministic kernels, with a same-numeric-profile incumbent
control. Historical fast-CUDA prediction differences are explicitly measured,
not silently attributed to architecture, and original predictions are unchanged.

Preflight 36185154679 passed all four synthetic/reference tests, three actual FIT
training steps on the real CUDA graph, nonzero graph gradients, and fresh-process
bitwise replay of both TUNE and HOLD prediction matrices (maximum error 0.0).
The preflight used the existing feature cache as an explicitly marked fixture;
it is not the new full-context comparison and supplies no new benchmark HOLD PD.
The fixture is rejected by the production training loader.

## Submitted execution
Actions run 36185747873 at commit 57b418e contains preflight, a bounded wait for the
completed cloud-verified feature bank, all 33 paired fits, independent prediction
replay, and Viper Cloud publication. It runs only on the original L4. At the
recorded check it was in preflight; no paired benchmark fit had completed.
Sources, all feature hashes, checkpoint decisions, per-seed TUNE/HOLD scores,
and verification receipts are exported. The approved production pointer cannot
be overwritten by this research workflow.

## Completed learning diagnosis

Both the FIT/TUNE trajectory audit and isolated first-step-gradient ablation are
complete. See [the measured diagnosis](ag_learning_audit.md), with cloud snapshots,
per-seed response accuracy, donor KL, and gradient evidence.
