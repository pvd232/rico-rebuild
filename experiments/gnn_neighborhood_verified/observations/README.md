# Conflict diagnostics • 123464

The worker verified the [submitted sources](worker.sha), the same corrected feature tensor and the same U initialization, steps and epochs. C began from initialization at 23:47:56 ET on December 21, 2026. D follows the full C fit. The original veto run is archived in the parent branch.

[Replay](replay.txt) checks all 180 eligible pre-graph coefficients against the B artifact, reproduces the previous C conflict flags on stored gradients, and rejects an injected zero coefficient. The stored gradients describe only the previous trajectory.

[The D fixture](synthetic-D.txt) uses artificial conflict flags and gradient summaries on U-matched steps. The last line is the expected rejection after replacing the scheduled pre weight by zero at step 57. Rerun with [check-reuse.sh](../check-reuse.sh) followed by [check-conflicts.sh](../check-conflicts.sh) from the repository root.

Only a completed arm with a full [Lean trace](../lean/Trace.lean), a successful VIPER gradient receipt and a certified TUNE score supports performance reporting. Raw training logs remain diagnostics.
