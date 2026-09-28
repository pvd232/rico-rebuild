# Graph trust gate and PPI-group withholding screen

All arms use the current fresh recipe: full128 teacher anchor1 through5 fading to0.1 at15, frozen teacher, student32, full alignment1, donor masking20%, exact reconstruction ridge0.01 and weight0.1. Two teacher seeds crossed with two student seeds; no ensembles or historical predictor supervision.

| Arm | Mean HOLD | Worst HOLD | Mean TUNE | HOLD change | HOLD wins | TUNE wins |
|---|---:|---:|---:|---:|---:|---:|
| reference | 0.578820268 | 0.578384730 | 0.349031835 | +0.000000000 | 0/4 | 0/4 |
| trust_gate | 0.578791568 | 0.578318733 | 0.349006084 | -0.000028700 | 1/4 | 0/4 |
| group_mask | 0.578815075 | 0.578437110 | 0.349207025 | -0.000005193 | 2/4 | 4/4 |

The trust gate loses mean HOLD and TUNE, winning only1/4 HOLD pairs. It learned nonconstant mixing: at32 the full-memory root alpha averages0.3038 with within-run standard deviation about0.0119, compared with its learned shared base0.3509. Thus the null result is not explained by an inactive gate. Group masking is effectively flat on HOLD (-0.000005193), with2/4 wins, while improving TUNE in all4 pairs (+0.000175189). Neither passes the declared HOLD confirmation gate. Retain the current random-mask recipe and do not add either graph change.

| Arm | Teacher | Student | HOLD change | TUNE change |
|---|---|---|---:|---:|
| trust_gate | 123460 | 123460 | -0.000033475 | -0.000000615 |
| trust_gate | 123460 | 123461 | -0.000046513 | -0.000025629 |
| trust_gate | 123461 | 123460 | +0.000031185 | -0.000033884 |
| trust_gate | 123461 | 123461 | -0.000065996 | -0.000042877 |
| group_mask | 123460 | 123460 | -0.000000304 | +0.000236423 |
| group_mask | 123460 | 123461 | +0.000010210 | +0.000162098 |
| group_mask | 123461 | 123460 | -0.000086907 | +0.000223049 |
| group_mask | 123461 | 123461 | +0.000056229 | +0.000079188 |

## What the interventions changed

The trust gate adds four parameters to the shared mixing logit, conditioned on visible observed-neighbor coverage, normalized message disagreement, receiver/message mismatch, and edge concentration. Fixed PPI edge weights, topology and observed-node clamping remain intact. Group masking uses connected FIT-induced PPI groups capped at32 members and the exact same total hidden budget. The ordinary full-FIT graph remains the auxiliary reconstruction path; the masked graph is used for retrieval/alignment.

Preflight 20-mask averages:

| Mask | Hidden fraction | PPI-edge both hidden | KNN16 surviving fraction | Fully hidden groups |
|---|---:|---:|---:|---:|
| random | 0.200420 | 0.037943 | 0.797949 | 0.061029 |
| group | 0.200420 | 0.101108 | 0.794897 | 0.140074 |

## FIT cell diagnostics

Five disjoint random half-bag partitions per teacher, over 1422/1427 perturbations with at least8 cached cells. There are 169637 selected FIT cells. Cell-count quantiles min/p10/median/p90/max: [5.0, 46.0, 116.0, 192.0, 192.0]. This reuses the fixed selected bags, not the entire source-cell pool.

Median response-coordinate reliability: 0.851340. Coordinates below0.5: 0/64. Their share of measured split noise: 0.000000. Reliability-scaling criterion met: False.

| Teacher | Mean split-key cosine | Median split-key distance | Median distance / nearest-other distance | FIT LOO correlation drop | Donor KL |
|---|---:|---:|---:|---:|---:|
| 123460 | 0.683245 | 0.285731 | 1.048180 | 0.019739 | 0.127480 |
| 123461 | 0.683050 | 0.285552 | 1.047096 | 0.019918 | 0.129692 |

Teacher-resampling criterion met: True. Resampling: mean median split-key cosine distance>.02 or mean FIT LOO corr drop>.01. Scaling: >=8/64 axes reliability<.5 carrying >25% split noise.

The coordinate reliability diagnostic does not support noise-based rescaling: all64 axes exceed0.5, with median0.8513. Teacher keys are much more sampling-sensitive: average half-bag cosine is about0.68 and median split-key displacement is comparable to the nearest-other-perturbation distance. FIT LOO correlation drops about0.02. This meets the declared resampling threshold and motivates the separate same-size teacher cell bootstrap follow-up, documented in direct_mil_teacher_bag_bootstrap_protocol_2026-09-28.md. No new consistency loss is imposed.

These are FIT-local diagnostics. The student and teacher have seen FIT; fixed preprocessing and shared control-estimation errors remain. Split-half reliability does not establish OOS reliability. Smaller half-bags stress sampling variance and cannot by themselves prove that full192 bags are inadequate.

## Per-epoch losses and verification

Raw/weighted alignment, reconstruction MSE, ridge penalty, retrieval losses, gradient norms/cosines, masking behavior, and gate distributions are saved every epoch. Teacher component losses are also saved every epoch. Full-FIT reference losses and masked-minibatch losses refer to different information regimes.

All 60 checkpoints replayed with maximum error 0.0. Neutral gate prediction error: 0.0; hidden-seed poison errors: {'random': 0.0, 'group': 0.0}. Reference reproduction is recorded in anchor_verification.json.

Executed source: `c0a5bddda069def3d81f1e0c897a1ea522d4e052`. [Run](https://github.com/pvd232/rico-rebuild/actions/runs/36408264217). Cloud revision: `0e169e48530a7241b28e2c8380d857cc0f2c37dd537701980c6d5ad524287447`; 319 files individually verified.

- [Checkpoint receipts](graph_trust_groups_20260928/receipt.json), [decision and paired metrics](graph_trust_groups_20260928/decision.json).
- [Student loss CSV](graph_trust_groups_20260928/student_loss_trajectories.csv), [teacher loss CSV](graph_trust_groups_20260928/teacher_loss_trajectories.csv), [loss figure](graph_trust_groups_20260928/loss_trajectories.png).
- [Gate and mask figure](graph_trust_groups_20260928/gate_and_mask_diagnostics.png), [cell figure](graph_trust_groups_20260928/cell_diagnostics.png), [raw cell diagnostics](graph_trust_groups_20260928/cell_diagnostics.json).
- [Protocol](direct_mil_graph_trust_groups_protocol_2026-09-28.md), [pre-execution review](direct_mil_graph_trust_groups_review_2026-09-28.md).

HOLD is adaptive development data. The fixed32 endpoint determines this screen;16 is secondary. The third-teacher gate requires mean HOLD gain>=0.0002, >=3/4 wins and worst HOLD decline<=0.0001. The current adopted recipe remains unchanged unless a subsequent decision is explicitly recorded.
