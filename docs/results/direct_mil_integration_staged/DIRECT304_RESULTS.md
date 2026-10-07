# Direct304: bottleneck removed, retrieval geometry remains the performance issue

The requested architecture is implemented and retained as a separate candidate:
normalized response128 plus normalized full biological176 feed one shared learned
304x304 metric and learned temperature. H176->64, its Family64-preferring anchor
and its optimizer group are absent, not frozen or zeroed. There is no additive
family score. All five checkpoints replay exactly. This completes the structural
patch; the short calibration has not recovered the previous HOLD score.

## Complete fixed16 comparison

| Scorer | W LR / student LR | TUNE PD | HOLD PD | HOLD vs192D baseline |
|---|---:|---:|---:|---:|
| Frozen192D + H |0.03|0.366632033|0.590760248|0.000000000|
| Direct304 |0.03|0.365101417|0.586259309|-0.004500939|
| Direct304 |0.1|0.365448079|**0.586449015**|-0.004311233|
| Direct304 |0.3|**0.365460056**|0.585909374|-0.004850874|
| Direct304 |1.0|0.365231753|0.585558948|-0.005201300|

The retained direct304 candidate is0.3x, selected by TUNE. Its advantage over
0.1x on TUNE is only0.000011976;0.1x has the highest observed direct304 HOLD.
Both are preserved. Do not present the highest-HOLD configuration as the
TUNE-selected winner. All models share teacher25, student seed123460, matched
initialization and training streams, fixed16 epochs and readout gain1. This is
one-seed development evidence. The192D frozen model remains the historical
comparator; the no-H implementation is not reverted because a lift was absent.

## Gradient and magnitude findings

![Measured FIT gradient and geometry traces](../../../archive/reports/direct_mil_integration_staged/direct304_diagnostics.svg)

Diagnostics use the same fixed128 FIT perturbations and hidden-donor mask at
initialization and every epoch. Gradient probes do not change parameter .grad
or the training RNG streams. All loss gradients are measured after their actual
objective weights. RMS values account for differing parameter-block sizes.

For the TUNE-selected0.3x model at epoch16:

| Diagnostic | Measurement | Interpretation |
|---|---:|---|
| W response-column retrieval-gradient RMS |3.289e-5|Response receives a learning signal|
| W Family64-column retrieval-gradient RMS |2.322e-5|Family receives a learning signal|
| W interaction112-column retrieval-gradient RMS |2.333e-5|Interactions are not gradient-starved|
| W singular-value range |0.5793 to1.3630|Full rank, without collapse|
| W condition number |2.3528|Moderate learned anisotropy|
| W effective rank |301.85 /304|Broad metric capacity remains active|
| Gram/retrieval W gradient-norm ratio |37.88%|Regularization materially constrains learning|
| Gram/retrieval W gradient cosine |-0.4514|The two directions partly oppose|
| Student response/alignment gradient cosine |+0.4735|Alignment broadly agrees with response fitting|
| Student response/reconstruction gradient cosine |-0.1036|Mild opposing direction on the fixed probe|

The initial Family64 and interaction112 blocks each have FIT per-coordinate
RMS1. This is not a gross input-unit mismatch. Both retain their existing
FIT-derived scaling, and the176 block is normalized jointly. The diagnostics
do not justify independently hand-weighting the two blocks.

The scoring geometry changes substantially:

| Fixed-probe scorer-only diagnostic |192D + H|Direct304,0.3x|
|---|---:|---:|
| Family permutation donor-weight TV |0.60419|0.19052|
| Interaction permutation donor-weight TV |0.04611|0.34473|
| Response permutation donor-weight TV |0.49260|0.56859|
| Family component mean squared norm before final normalization |1.03723|0.33364|
| Interaction component mean squared norm before final normalization |0.03346|0.63823|
| Response component mean squared norm before final normalization |0.99002|1.07054|

Component energies are not additive fractions: the transformed blocks also
have measured cross terms. Permutation TV measures sensitivity of donor weights,
not whether a block helps generalization. Query representations and donor keys
are held fixed for the biological-block permutations.

The teacher-alignment loss barely changes,0.240055 to0.240098, and the weighted
reconstruction auxiliary barely changes,0.093331 to0.093339. The weighted
retrieval objective changes from0.072127 to0.075123. This localizes the observed
training deficit to retrieval rather than a large change in teacher matching.

## What the rate follow-up resolved

Increasing W rate from0.03x to0.1x improved both endpoints. A bounded follow-up
tested0.3x and1.0x while retaining all other settings. Faster rates continued
to lower FIT retrieval loss but did not recover HOLD. At1.0x the final condition
number reaches10.03 and Gram/retrieval gradient ratio44.53%; the matrix still
has finite gradients and remains full rank. Continuing to raise the rate is
not supported by this result. There were no clipped training steps in either
the initial comparison or the rate follow-up.

Removing H changes more than rank: the old biological input was normalize(Hx),
where H was anchored toward Family64; the new input is normalize(x). That
changes the biological neighborhood geometry and removes normalization after
the learned biological transform. The diagnostics are consistent with that
change mattering, but do not isolate its causal contribution from removing
the bottleneck and anchor. The next targeted question is whether full-dimensional
biological weighting/normalization can recover the useful geometry through
learning. These runs do not establish that the64D bottleneck is necessary.

## Reproducibility and retained artifacts

* Initial [protocol](DIRECT304_PROTOCOL.md), run
  [36545885541](https://github.com/pvd232/rico-rebuild/actions/runs/36545885541),
  source5bd9010f8c6db309e8cbbda9f1649059e031709b.
* Adaptive [rate follow-up protocol](DIRECT304_RATE_FOLLOWUP_PROTOCOL.md), run
  [36546296062](https://github.com/pvd232/rico-rebuild/actions/runs/36546296062),
  sourcec689a48aab892e0f706596179bb7533c32bac284.
* The follow-up used the first run's FIT diagnostics and development TUNE/HOLD
  outcomes. Each run froze its TUNE choice before reading its own HOLD results.
* Initial Viper revisionbf09032ea2c8fea4fb98b65a9c690a2df1717cbbcd8365599e10b01b7c5aa72a;
  follow-up revisionea3cbbb7920ef3931036e52c2165715a8be297b8775a3962bc7f950b85e810f2.
* The [candidate receipt](../../../archive/configs/frozen_direct_mil_direct304_candidate_2026-09-29.json)
  pins the0.3x model and references the preserved0.1x alternative. The original
  merged baseline receipt and its go-forward pointer remain unchanged.
* Raw receipts, complete per-epoch diagnostics, loss traces, clipping counts,
  first-step optimizer-update magnitudes and cold-replay verification are in
  [the initial run](../../../archive/reports/direct_mil_integration_staged/runs/36545885541) and [the follow-up](../../../archive/reports/direct_mil_integration_staged/runs/36546296062).
  [Plot data](../../../archive/reports/direct_mil_integration_staged/direct304_diagnostic_data.json) and the repository plotting script
  reproduce the figure without training.

Preflight verified H/anchor removal, optimizer coverage, identical student/GNN
initialization, nonzero interaction gradients, graph/GenePT gradients after
warmup, hidden-donor mutation invariance and analytical Gram gradients. The
control reproduced the frozen model, optimizer and predictions exactly. All
five checkpoint replays had maximum prediction error0; source hashes and both
Viper publications were verified. No additional training is queued.
