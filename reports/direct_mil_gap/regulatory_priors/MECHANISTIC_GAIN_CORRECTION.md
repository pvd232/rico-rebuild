# Matched correction of the inherited AG projection gains

## Decision fixed before this run

The [completed unconstrained experiment](MECHANISTIC_HETEROGRAPH.md) exposed an
implementation omission: the new activity/readout was bounded, but the two
original AG evidence maps remained unconstrained. Their combined spectral gain
grew from 8.83 to 14.58. This follow-up corrects that omission during training.
It is an explicitly subsequent development experiment, not a new untouched test.

The only training change is projection of each original evidence map onto the
unit spectral-norm ball before training and after every Adam update. Singular
values below one are preserved. Consequently, these two maps cannot amplify
their input in Euclidean norm, separately or in composition. This is a bound on
these maps; gates, aggregation and the rest of the network are distinct factors.

The original graph, evidence, identifiers, activity/readout architecture,
teacher alignment weight, other losses, Adam moments, starting checkpoint,
learning-rate schedule, random streams, and 16-epoch endpoint remain fixed.
The projection changes the initial prediction; that effect is recorded
separately from the subsequent training effect. This is projected joint
optimization, with no frozen backbone or fitted baseline-error targets.

All three arms are repeated: AG continuation, real mechanism targets and the
same coverage/scale-matched target shuffle. Each arm sees all 1,703 FIT examples
each epoch. The existing successful heterogeneous score remains a historical
reference. There is no gain-bound grid search or checkpoint selection. The
unit bound is chosen for its non-amplification property, not from score tuning.

The integration gate must pass within 90 seconds. During full training we log
each loss's signed pressure on the original maps, the actual Adam update before
projection, and the post-projection geometry. All epochs must respect the
bound. Saved final checkpoints are then replayed and receive the same route and
readout interventions as the first run. All training and diagnostics use GitHub
Actions on mantra-rico-l4.

This correction does not remove the separate base-only readout fitting path,
change unknown-sign initialization, or establish that the mechanistic branch
will become useful. Those limitations remain explicit so the result can be
attributed to the gain constraint. Correct evidence must still beat the matched
null before any biological-information benefit is claimed.

Status: dispatched at [9bbe9c97](https://github.com/pvd232/rico-rebuild/commit/9bbe9c97e13c026b8ffa86db4dec9dfb9df47540),
[GitHub Actions run 36714313756](https://github.com/pvd232/rico-rebuild/actions/runs/36714313756).
The [execution receipt](mechanism_gain_v1/github_receipt.json) will distinguish
completed measurements from pending work.

The first attempt failed its spectral-feasibility assertion during integration,
before full training. Projection and norm measurement now use float64 on the
same GPU, with one cast back into the float32 model. A repeated-projection
regression test runs on CPU and CUDA. The failure is preserved in the receipt.
