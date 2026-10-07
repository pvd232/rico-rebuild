# Fresh MIL training, 7 October 2026

A new MIL teacher and predictor were trained from the existing frozen prepared
inputs with seed 123464. Acquisition, training and evaluation took 465.82 seconds
on an NVIDIA L4. Seven passes completed; TUNE selected pass six.

| Measurement | Result |
| --- | ---: |
| TUNE Pearson Δ | 0.6628920542935494 |
| HOLD Pearson Δ | 0.6245667841450133 |
| Separate inference versus native evaluation | Exact equality |

[results.json](results.json) contains the final measurements and source commits.
[pipeline.json](pipeline.json) connects input acquisition to the native training
run. [records/training.json](records/training.json) records training termination
and checkpoint selection. [records/local_retention_check.json](records/local_retention_check.json)
checks the copied prediction arrays and checkpoint digest.

The first standalone inference initialized CUDA before setting its workspace
configuration and differed by at most 8.34465e-7. Its output and original score
remain in `mil_hold_reload.npz` and `records/evaluate.json`. After the startup
repair, `mil_hold_reload_fixed.npz` matched native evaluation exactly. Training
was not repeated for that repair.

The native acquisition and training records live in
[fresh_training_20261007_inputs](../fresh_training_20261007_inputs/) and
[fresh_training_20261007_mil_123464](../fresh_training_20261007_mil_123464/).
Their large binary artifacts are excluded from ordinary Git additions. The
[cloud archive](snapshot_archive.json) retains the complete native store,
runtime, prepared-input acquisition, teacher and predictor artifacts, training
snapshots, and both standalone prediction outputs. Restore it to
`/home/machina/rico-train-run-20261007` to preserve the recorded absolute paths
and local-store identity. Scratch workspaces are excluded.

The task used `rico-train-20261007` in `us-central1-a`, restored from the existing
source-workspace snapshot after the original GPU zones reported no capacity.
The VM disk retains the run workspace for inspection. The machine was stopped
after collecting the results; see [resources.json](resources.json).

This run did not rebuild original-source inputs, refit control programs, train
Hopfield, perform independent confirmation, or change frozen model pointers.
Source validation is recorded in
[the quality report](../../archive/quality/mil-full-training-20261007/REVIEW.md).
