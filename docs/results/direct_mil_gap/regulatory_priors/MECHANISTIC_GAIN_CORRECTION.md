# Matched correction of the inherited AG projection gains

**All three full runs and final checkpoint diagnostics completed successfully.
The gain constraint works; the predictive improvement criterion is not met.**
This is the latest completed result. The first full run is preserved in
[the implementation report](MECHANISTIC_HETEROGRAPH.md).

The execution is pinned to
[61d661d0](https://github.com/pvd232/rico-rebuild/commit/61d661d077a19b48f3b1f0895f6faf1894cce2e8),
[Actions run 36715056818](https://github.com/pvd232/rico-rebuild/actions/runs/36715056818),
[job 109885842385](https://github.com/pvd232/rico-rebuild/actions/runs/36715056818/job/109885842385).
The rebuilt graph has exactly the same SHA-256 as the first experiment. Every
arm repeats the same 224 FIT updates and training/hiding streams.

## Final scores and what they mean

| Fixed endpoint | TUNE | HOLD |
| --- | ---: | ---: |
| Previous successful heterogeneous checkpoint, historical reference | 0.662508 | 0.618853 |
| Unconstrained real mechanism arm, 16 continuation epochs | 0.660887 | 0.615511 |
| Constrained AG continuation control, 16 continuation epochs | 0.660956 | 0.615967 |
| Constrained real mechanism arm, 16 continuation epochs | 0.660777 | 0.615824 |
| Constrained target-shuffled arm, 16 continuation epochs | 0.660733 | 0.615825 |

The constraint improves the real arm's HOLD by 0.000313 relative to the matched
unconstrained arm, while reducing TUNE by 0.000110. Correct evidence versus
shuffled evidence is +0.000045 on TUNE and -0.000002 on HOLD. The corresponding
paired target-bootstrap intervals include zero on both splits: TUNE
[-0.000033, 0.000136], HOLD [-0.000058, 0.000058]. This is not a demonstrated
benefit from biological assignment. The real arm also trails the continued AG
control on both splits. The older successful heterogeneous checkpoint is a
historical reference and was not retrained in these experiments.

![Constrained-run learning curves](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/training_curves.png)

The distinction between projection and training matters. Before training,
projection improves the real arm's HOLD by 0.000494, to 0.618675, while reducing
TUNE by 0.000353. Subsequent training takes HOLD down to 0.615824 and TUNE from
0.662003 to 0.660777, while FIT monitor PD rises from 0.422670 to 0.437519.
The continued control deteriorates too. Therefore, the two dominant projection
gains are **not a sufficient explanation or cure for the overfitting**.
This experiment does not identify whether particular other parameters compensate
for the constraint; that must not be asserted from the score change alone.

## The constraint and loss pressure were measured directly

Both original AG projection norms remained at or below 1 within float32
rounding throughout every completed epoch. Their final composed norm is
0.999850 in the real arm, versus 14.582036 in the unconstrained real arm.
Thus the continued degradation is not a failed or inactive constraint.

The table reports signed pressure to increase each map's overall scale, from
the **first FIT minibatch** at the indicated epoch. Positive means that ordinary
gradient descent favors increasing the map's scale. These are weighted loss
derivatives, not gradient norms or a decomposition of Adam's momentum.

| Epoch | Gene prediction: first map | Alignment: first map | Gene prediction: second map | Alignment: second map |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.00003168 | 0.00074652 | 0.00004751 | 0.00084780 |
| 8 | 0.00001732 | 0.00040026 | 0.00001968 | 0.00052069 |
| 16 | 0.00004963 | 0.00012148 | 0.00006919 | 0.00043432 |

Alignment supplies roughly 18–26 times the gene-loss pressure at the early/mid
snapshots. But the actual prediction loss also pushes both maps upward: this is
not evidence that alignment is the sole cause. At the first recorded update,
Adam moves the composed norm from approximately 1 to 1.030445; projection returns
it to 0.999976. At epochs 8 and 16, the corresponding pre-projection norms are
1.014029 and 1.004923. The optimizer therefore continues to seek amplification,
and the implemented constraint actively prevents it. Radial scale pressure is
used here because repeated top singular values do not define a unique dominant
spectral direction. All losses and actual updates are in
[gain_comparison.json](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/gain_comparison.json).

## What still fails after the correction

The new mechanisms remain weak in the evaluated prediction. Disabling them
changes HOLD by only +0.000003 and TUNE by -0.000026. Replacing the entire added
readout with its identity function improves HOLD by 0.000164 and TUNE by
0.000059, while reducing FIT monitor PD by 0.001734. The latter moves HOLD
predictions by RMS 0.013093; removing mechanism input moves them by 0.000301.
Most of the extra readout's FIT improvement therefore comes from transforming
the existing prediction, with little contribution from the mechanistic input.
The projection bounds do not prevent that base-only fitting path.

Disabling the original AG backbone relations still improves HOLD by 0.001164
and TUNE by 0.000012. This retains AG-derived activity terminal targets and is
not an ablation of all AG information. The diagnostic implicates the remaining
use of the AG message path, not only its two spectral gains. It does not validate
removing the graph from a freshly trained model.

All unsigned terminal coefficients remain positive after their +0.2
initialization; the final readout gain is 0.040240, versus 0.040000 initially.
GO-CAM removal changes HOLD prediction RMS by only 1.32e-7. These facts show that
structural coverage and finite gradients did not establish adequate learning of
unknown effects. They do not prove that a specific biological coefficient ought
to be negative or that the acquired evidence contains no useful information.

The corrected experiment narrows the diagnosis: an easy readout fitting path,
limited learning of the mechanism input, and continued overfitting survive a
verified bound on the dominant AG maps. The next substantive model revision must
address how unknown process effects enter the jointly trained predictor and
demonstrate useful learning against the matched null. More source acquisition,
a smaller post-hoc scalar, or a longer unchanged continuation does not follow
from these results. No successful biological-generalization claim is made.

## Validation and receipts

The integration gate passed in 42.63 seconds. Full training took 36.42 minutes
for all three arms, followed by 35.37 seconds of final diagnostics. Peak CUDA
allocation was 11,951,079,424 bytes. There were zero clipped steps and no
nonfinite gradients. Every final model replayed its stored scores within the
3e-7 tolerance. The final checkpoint hashes were also verified against the
downloaded artifact. The full graph, GPU execution, joint optimization, source
provenance and split policy are described in the implementation report.

- [Complete metrics and training curves](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/full_training.json),
  [paired comparison](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/comparison_summary.json),
  [gain comparison and loss pressure](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/gain_comparison.json).
- [All saved-checkpoint interventions](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/diagnostics.json),
  [per-perturbation final scores](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/full_per_perturbation_scores.npz),
  [per-perturbation intervention scores](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/diagnostic_scores.npz).
- [Model and diagnostic artifact](https://github.com/pvd232/rico-rebuild/actions/runs/36715056818/artifacts/11097258230).
- [Exact hashes, arm modes, code and artifact receipt](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/github_receipt.json).

The artifact expires on 2026-10-30. Metrics, plots, source receipts and hashes are
also committed to the repository. This is a single-seed development comparison;
the bootstrap assumes exchangeable targets and omits seed/search uncertainty.
HOLD has been repeatedly inspected and is not a fresh final paper test.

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

First attempt: dispatched at [9bbe9c97](https://github.com/pvd232/rico-rebuild/commit/9bbe9c97e13c026b8ffa86db4dec9dfb9df47540),
[GitHub Actions run 36714313756](https://github.com/pvd232/rico-rebuild/actions/runs/36714313756).
The [execution receipt](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_gain_v1/github_receipt.json) distinguishes the
failed integration attempt from the successful complete retry.

The first attempt failed its spectral-feasibility assertion during integration,
before full training. Projection and norm measurement now use float64 on the
same GPU, with one cast back into the float32 model. A repeated-projection
regression test runs on CPU and CUDA. The failure is preserved in the receipt.
