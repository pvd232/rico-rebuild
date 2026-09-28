# Stronger KL and fresh inference training — results

Best warm checkpoint: **HOLD 0.580311073**, warm_rank8_kl10_e1. Best fresh checkpoint: **HOLD 0.577963648**, fresh_dense_anneal_e16. Both are single models. The original authoritative freeze remains unchanged.

Stronger KL preserved the warm model and improved the observed score by only 0.000076925 versus the original, and 0.000048892 versus previous KL1. This single-seed development difference does not establish an accuracy gain. The earlier unchanged-scorer continuation control scored0.580270333, also essentially tied.

Fresh student/GNN/metric training learns useful predictions but has not matched0.58. Removing KL led to worse HOLD despite lower FIT losses. Fixed KL1 was still improving slowly at24epochs. Increasing fresh KL to3 or10 produced closer donor distributions without better HOLD. Annealing reached the best fresh score when KL first reached zero, then declined over eight additional unanchored epochs.

## Best observed checkpoints

| Configuration | Experiment epoch | HOLD | TUNE | HOLD change from frozen |
|---|---:|---:|---:|---:|
| Original frozen | 0 | 0.580234148 | 0.348764106 | 0 |
| Previous warm rank8, KL1 | 4 | 0.580262181 | 0.349010971 | +0.000028033 |
| Warm rank8, KL3 | 2 | 0.580301234 | 0.348896635 | +0.000067086 |
| Warm rank8, KL10 | 1 | 0.580311073 | 0.348750006 | +0.000076925 |
| Warm full matrix, KL1 | 2 | 0.580199377 | 0.348956117 | -0.000034771 |
| Fresh full matrix, KL0 | 4 | 0.568360726 | 0.347190720 | -0.011873422 |
| Fresh full matrix, KL1 | 24 | 0.577762028 | 0.347311398 | -0.002472119 |
| Fresh full matrix, KL3 | 16 | 0.577334585 | 0.347980923 | -0.002899562 |
| Fresh full matrix, KL10 | 24 | 0.576468518 | 0.348320802 | -0.003765630 |
| Fresh full matrix, KL1→0 | 16 | 0.577963648 | 0.347185693 | -0.002270500 |

Warm epochs are additional to17trained student epochs. Fresh epochs are the total inference-model training epochs. Dense arms have206,211 trainable parameters; rank8arms172,611. Best scores are selected among saved evaluations, not every minibatch or every epoch.

## Fresh learning curves

| Epoch | KL0 | KL1 | KL3 | KL10 | KL1→0 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.526560384 | 0.526560384 | 0.526560384 | 0.526560384 | 0.526560384 |
| 4 | 0.568360726 | 0.573681489 | 0.573665792 | 0.574435231 | 0.573681489 |
| 8 | 0.567857257 | 0.576428246 | 0.575923626 | 0.575456793 | 0.576428246 |
| 16 | 0.560949685 | 0.577539064 | 0.577334585 | 0.576355357 | 0.577963648 |
| 24 | 0.560995316 | 0.577762028 | 0.577264819 | 0.576468518 | 0.577128653 |

All five fresh variants start from bit-identical random weights and use identical minibatches. The KL3/10 follow-up imports the unchanged training implementation and verifies the initial-state tensors exactly against the first run. Fixed KL1 and annealing are identical through epoch8, as the scores confirm. Both learning rates decrease1e-3→1e-4 at epoch17; the annealed penalty declines1→0 over epochs9–16.

## What the losses show

| Fresh arm | FIT response loss e1→e24 | FIT identity loss e1→e24 | Raw FIT donor KL e1→e24 |
|---|---:|---:|---:|
| Fresh full matrix, KL0 | 0.102276→0.066161 | 0.770589→0.134730 | 0.512654→0.475395 |
| Fresh full matrix, KL1 | 0.100837→0.078182 | 0.810254→0.172412 | 0.443471→0.021337 |
| Fresh full matrix, KL3 | 0.100793→0.079244 | 0.844802→0.229733 | 0.440125→0.020766 |
| Fresh full matrix, KL10 | 0.100613→0.079471 | 0.865601→0.303106 | 0.433152→0.017832 |
| Fresh full matrix, KL1→0 | 0.100837→0.076478 | 0.810254→0.169891 | 0.443471→0.040576 |

The response loss is coefficient MSE plus0.2*(1−correlation). Raw KL is multiplied by the declared strength in the objective. With no KL, training keeps improving while HOLD declines: this is evidence of a transfer/generalization problem in this setup, not failure to optimize. KL10 gives tighter donor-distribution matching but worse teacher-key identity alignment and HOLD than KL1; the trial does not establish a causal explanation for that tradeoff.

## Scope and interpretation

Fresh means the student MLP, GNN message matrix, GenePT projection, GNN mixing parameter and full shared metric were initialized without trained inference weights. All Linear layers were reset, including the graph input block; the metric has iid random entries and no5/4block weights. LayerNorm and temperature use standard fixed initial values and are trainable. The teacher and its keys, descriptors, graph topology/response seeds, coefficient donor values, decoder and control readout remain frozen. This is not joint teacher–student training from raw cells.

The learned scorer has one normalized192D query/donor similarity and a learned positive temperature. There is no separate fixed Family64 score at inference, but Family64 remains an input and family-based graph construction remains upstream. Warm runs retain the old geometry in initialization. Fresh fixed-KL runs learn from its frozen donor distributions; even annealing retains knowledge acquired during that phase. KL0 removes that scorer reference from the loss but still uses the response teacher and upstream representations.

The warm full-matrix control stays near baseline, so merely allowing the larger matrix did not produce a gain. Fresh versus warm comparisons also change training duration and LR schedule; this is a feasibility panel, not a pure causal initialization ablation. The stronger fresh follow-up was chosen after seeing the first panel, and all scores use the original HOLD development population. No alternate branch scores or ensembles are included.

Practical conclusion: retain the warm learned-metric candidate for current use if choosing a heuristic-free inference scorer. KL10 is numerically best here but nearly tied with KL1/3 and the original; do not claim a meaningful accuracy improvement. Fresh KL1 is the cleaner continuation candidate for future joint-training work because it is still improving, while more KL or fully removing the anchor did not close the remaining gap. Fully joint fresh teacher/student training remains untested.

## Receipts and verification

- [Highest warm learned metric](unified_metric_candidate.json): exact checkpoint, factory arguments, source, input artifacts and cloud revision.
- [Highest fresh checkpoint](fresh_start_candidate.json): annealed KL at epoch16.
- [Fixed-KL fresh checkpoint](fixed_kl_fresh_candidate.json): KL1 at epoch24.
- [Initial panel protocol](../direct_mil_metric_fresh_protocol_2026-09-27.md) and [stronger fresh protocol](../direct_mil_metric_fresh_strong_protocol_2026-09-27.md).

Both workflows completed successfully. All39saved checkpoints replayed with maximum prediction/metric error0.0. The original frozen baseline reproduced exactly. Reference distributions and fresh initial states regenerated exactly. Warm initialization parity maximum coefficient difference was1.430511e-6, within the declared2e-6 tolerance. Gradients reached query and donor projections, the student and GNN modules; FIT self-donation was zero.

- Run [36361914830](https://github.com/pvd232/rico-rebuild/actions/runs/36361914830); source `81583c9dbc07f9428fac8b6970843af279cbf126`; 28 replayed checkpoints; 142 verified cloud files (656,467,354 bytes). Cloud revision `21238f5a2bd9b23a2783dc8e55722fd99ca2432fa7ddb046b7a4f67371c80ffd`.
- Run [36362201675](https://github.com/pvd232/rico-rebuild/actions/runs/36362201675); source `fbc0d0dcc2a896a12400dce3702524b124f467fb`; 11 replayed checkpoints; 97 verified cloud files (372,240,877 bytes). Cloud revision `00ac8acb9f831e5445aeb42e1dc1c599adf8da4ba22ac84cf18ed3671f3e2b16`.

The cloud manifest includes source and dependency snapshots, every checkpoint, predictions, raw curves, reference distributions and initialization state. The second panel’s automatic winner is the original baseline; its fresh candidate checkpoints are explicitly identified in its results. The first panel’s winner is warm rank8KL10. These are experimental candidates; the authoritative configuration and pointer were not changed.
