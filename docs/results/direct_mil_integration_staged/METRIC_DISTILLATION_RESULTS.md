# Shared-metric distillation: no established HOLD gain

The implementation is complete and calibrated in two short L4 runs. Keep the
frozen teacher25/H0.3x/student16 baseline: TUNE0.366632033, HOLD0.590760248.
Using the shared metric for alignment is essentially neutral when that loss
does not update the metric itself. Letting alignment also update W/H improves
TUNE but lowers HOLD in this matched seed. The small HOLD improvement from
weaker alignment is reproduced by ordinary raw-cosine distillation.

## All measured outcomes

| Alignment | Weight | Alignment updates W/H | TUNE PD | HOLD PD | HOLD vs baseline |
|---|---:|---|---:|---:|---:|
| Frozen raw cosine |1|No|0.366632033|0.590760248|0.000000000|
| Shared metric |2|Yes|0.367139428|0.588984379|-0.001775869|
| Shared metric |1|Yes|**0.367271543**|0.590167208|-0.000593040|
| Raw cosine |0.5|No|0.366577472|**0.590959662**|+0.000199414|
| Shared metric |2|No|0.366633526|0.590755459|-0.000004789|
| Shared metric |1|No|0.366580819|0.590956835|+0.000196586|

W/H remain trained by retrieval and their original regularizers in every arm.
The last two rows detach them only within the alignment calculation. All
students use seed123460, fixed16 epochs, the same frozen25-epoch teacher and
matched initialization, minibatches and20% donor withholding. The raw1 control
was repeated in both runs and reproduced the frozen baseline exactly.

At W=I, adding the identical normalized biological vector to both sides halves
cosine distance. Consequently metric weight2 matches raw weight1 initially,
and metric weight1 matches raw weight0.5. Preflight verified identical initial
loss and maximum response-gradient difference4.66e-10.

## What the paired controls establish

* Geometry with response-gradient-matched weight: shared-metric2 with detached
  W/H versus raw1 changes TUNE by+0.000001493 and HOLD by-0.000004789.
* Geometry at half strength: shared-metric1 with detached W/H versus raw0.5
  changes TUNE by+0.000003347 and HOLD by-0.000002828.
* Removing alignment's W/H updates recovers0.001771080 HOLD at weight2 and
  0.000789626 HOLD at weight1, while reversing their TUNE gains. This localizes
  the differences to that gradient path in this seed; it does not establish
  a general explanation of TUNE/HOLD divergence.

Live alignment raised FIT metric-space cosine while slightly lowering raw
student/teacher cosine. W response energy moved from0.99828 to about0.99494,
and biological energy from1.00101 to about1.00614. Retrieval remained sensitive
to response permutation and W remained full rank. The evidence supports a
modest change in geometry, not catastrophic metric collapse.

Both half-strength arms improve HOLD by about0.0002 but slightly reduce TUNE;
that result does not establish a benefit from metric unification. There is no
reason from these comparisons to replace the frozen baseline.

## Implementation and selection

The reusable helper is `rico.domain.metric_distillation.metric_alignment`.
It calls the exact existing `TransferStudent.embed` on query and teacher key.
The teacher key is detached. By default the shared W/H receive alignment
gradients from both sides. `detach_metric=True` preserves identical forward
values while sending alignment gradients only into the student/graph; W/H
continue learning from retrieval. Inference is unchanged. The teacher's own
training objective was not changed, and it was not jointly retrained.

The initial predeclared comparison selected metric1 by TUNE before HOLD was
read. The bounded gradient-routing follow-up was designed after reviewing the
initial development results, including HOLD. Within that follow-up, TUNE
selected metric_stop2 before its HOLD results were read. Neither selection is
silently replaced with the highest-HOLD arm. This is one-seed development
evidence; no independent-test or cross-seed improvement is claimed.

## Receipts

* [Initial protocol](METRIC_DISTILLATION_PROTOCOL.md), run
  [36543551064](https://github.com/pvd232/rico-rebuild/actions/runs/36543551064),
  source562d036d57b77e98c6d359579e2bd324b0c86059.
* [Gradient-routing protocol](METRIC_ROUTING_FOLLOWUP_PROTOCOL.md), run
  [36543947436](https://github.com/pvd232/rico-rebuild/actions/runs/36543947436),
  sourcebfc348d40c0b559308e62435ce3e948a75e1b51e.
* [Initial raw receipts](../../../reports/direct_mil_integration_staged/runs/36543551064) and
  [follow-up raw receipts](../../../reports/direct_mil_integration_staged/runs/36543947436) include every outcome, selection,
  prediction/checkpoint hash, provenance reference and verification result.

All seven saved checkpoints replayed with prediction maximum error0 in fresh
processes. Both controls matched frozen model/optimizer tensors and predictions
exactly. Hidden-donor mutation, shared/stop-gradient routing and immutable input
checks passed. Both Viper publications were verified. The frozen baseline and
go-forward pointer are unchanged; no further run is queued by this sprint.
