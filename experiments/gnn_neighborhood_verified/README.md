# GNN neighborhood placement with conflict diagnostics

This amendment applies to the [reviewed training protocol](protocol.md). It keeps the loss definitions and the coefficient formula from section 5. A reported conflict has no effect on training. The [earlier run](https://github.com/pvd232/rico-rebuild/tree/ea62d500b049a47f85eefa478a9ad59232010da6/experiments/gnn_neighborhood_verified) remains frozen.

## What changes

For every active branch, use the scheduled pre-veto coefficient on the entire auxiliary loss. Every reached parameter receives its usual contribution through autograd. Record the blocks whose gradient cosine falls below −0.5 when both norms exceed 10⁻¹². A conflict changes neither the coefficient nor which blocks receive gradients. Conflict counts, clipping frequency and representation collapse are diagnostics. They cannot trigger early stopping or select a checkpoint.

The 44-step warm-up, ramp through step 58, per-block 25% norm budget, global norm clipping at 5, AdamW state, decoder gain schedule and fixed epoch 16 remain as reviewed. A zero reference norm can still give a zero coefficient under the budget formula. An invalid input, missing expected gradient path, nonfinite value, changed pairing, invalid donor or failed integrity check invalidates a run.

## Evidence for seed 123464

The prior [R](evidence/R.json), [U](evidence/U.json), [A](evidence/A.json) and [B](evidence/B.json) receipts remain associated with their original runs. U and A never used a conflict policy. B's 180 eligible coefficients were checked against the new calculation. The old C prefix in [evidence](evidence) is baseline evidence for testing the amendment only. Both C and D start fresh with the same paired initialization and hidden sets. D splits the budget equally. No run resumes from a partially updated C.

The [Lean replay](lean/Trace.lean) requires all 224 rows and checks recorded scheduled and applied coefficient equality. It checks the 44-step warm-up against U, pairing and branch activation, and counts batches with a conflict among the 180 eligible steps per branch. [VIPER](gate.py) recomputes the formula from gradient summaries and checks the minimum budget slack. The controller requires agreement on counts and successful certified observations before publishing. [TUNE scoring](score.py) independently checks the binary32 Pearson witnesses and the rational mean. Numerical kernels and the truthfulness of trainer logs remain empirical assumptions.

## Execution

From the isolated worktree use the pinned private U files and preparation inputs under `inputs/gnn_observe`. Run `bash experiments/gnn_neighborhood_verified/controller.sh` with a dedicated worker receipt. The controller verifies worker identity, submits both fits, collects the private artifacts, releases that worker, and publishes verified evidence to this branch. New results live in `observations/` and the `gnn_observed_*` VIPER run directories. Local tensors remain private.

A single seed establishes feasibility only. Keep HOLD sealed and reserve placement claims for the paired three-seed comparison. No change to the training objective is authorized by a diagnostic.
