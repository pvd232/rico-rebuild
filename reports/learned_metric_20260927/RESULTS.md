# Learned retrieval metric: completed short panel

Learning the two score strengths retains HOLD **0.5802090173**, versus the original freeze **0.5802341479** (difference -0.0000251305). The best unified metric scores **0.5798317233**; jointly training it with the student scores **0.5797083277**. These metric arms do not improve the freeze in this run. The original-scorer continuation control reaches **0.5802703331**, a +0.0000361852 development difference.

The learned-scale result is a possible replacement for the fixed numeric strengths, but it retains the additive Family64 cosine form and stays very close to its hand-tuned initialization. It does not demonstrate learning that geometry independently from scratch. The unified metric removes the separate fixed additive term but loses 0.0004024246 HOLD at its best observed checkpoint.

The original frozen receipt and go-forward pointer remain unchanged. One active student per prediction; no ensemble or coefficient correction.

## Matched comparison

Best HOLD among evaluated extra epochs 1, 2, 4 and 8 for each trained arm; TUNE is diagnostic. The epoch-zero freeze is reported separately.

| Configuration | Extra epochs | HOLD | TUNE | HOLD difference from freeze |
|---|---:|---:|---:|---:|
| Original frozen model | 0 | 0.580234148 | 0.348764106 | 0 |
| Learn only two score strengths | 1 | 0.580209017 | 0.348781205 | -0.000025131 |
| Learn shared metric, freeze student | 1 | 0.579831723 | 0.348626540 | -0.000402425 |
| Learn shared metric and student | 1 | 0.579708328 | 0.348548507 | -0.000525820 |
| Continue student, keep original scorer | 8 | 0.580270333 | 0.348898205 | +0.000036185 |

## What was learned

The scales-only arm has two trainable parameters and freezes the original graph/student. Its best checkpoint learns response-key scale **5.0604286194** and Family64 scale **4.0440983772**. These replace fixed values 5 and 4, retaining the same additive cosine scorer. The score-strength ratio remains near the starting ratio; HOLD top-10 donor overlap is 99.9634%, and mean total variation in donor weights is 0.00832. Most of the change is concentration rather than donor reordering.

The metric arms concatenate the normalized query128 and Family64 into 192D, and concatenate the frozen teacher key128 and donor Family64 similarly. The same learned W transforms both sides; both are normalized and scored with a learned positive temperature. The model retrieves unchanged raw FIT coefficient vectors.

W starts at diag(sqrt(5)*I128,2*I64), with temperature 1/9. It learns positive per-coordinate rescaling plus rank-8 cross-coordinate mixing: W=(diag(exp(d))+U@V.T)@W0. The full initial 192D geometry is retained; rank8 describes the update, not the representation dimension. There are 3,265 trainable scorer parameters. The metric-only arm freezes the original student; the joint arm also trains it.

The original response and identity losses are retained, with a proximity penalty on W. In contrast to the preceding residual experiment, there is no extra 0.25 response-loss weight. See the [predeclared protocol](../direct_mil_learned_metric_protocol_2026-09-27.md) for all optimizer and architecture details.

## Training and neighborhood diagnostics

- Every requested learned variant had its best evaluated HOLD after one extra epoch. Longer training lowered FIT loss but worsened HOLD and eventually TUNE.
- Metric-only HOLD decreased from 0.579832 at epoch1 to 0.575436 at epoch8. Its FIT response loss (MSE plus weighted correlation) fell from 0.078092 to 0.073907. The full objective including identity and proximity fell from 0.228093 to 0.224649.
- Joint-metric HOLD decreased from 0.579708 to 0.575094. Its FIT full objective fell from 0.230335 to 0.214768. This is consistent with poor transfer of the newly learned geometry, not a disconnected gradient path.
- The metric-only projection moved 2.29% in relative Frobenius norm by epoch1 and 8.87% by epoch8. HOLD top-10 donor overlap with the freeze fell from 97.36% to 85.46%; effective donor count fell from 215 initially to 178. The model is changing neighborhoods and concentrating retrieval.
- Frozen-student arms passed byte-for-byte encoder immutability checks. Nonzero gradients reached the shared metric through both query and donor outputs. The response teacher and raw key/value memory stayed frozen.

The tiny learned-scale loss and continuation-control gain are single-seed development differences, without an uncertainty estimate. This panel does not establish either as statistically different from the freeze, nor does it rule out other metric objectives or regularization. HOLD has been repeatedly used for development selection. No extra tuning followed this bounded panel.

## All evaluated checkpoints

| Checkpoint | HOLD | TUNE | Effective HOLD donors | HOLD top-10 overlap |
|---|---:|---:|---:|---:|
| `frozen_e0` | 0.580234148 | 0.348764106 | 215.10 | 1.0000 |
| `scales_only_e1` | 0.580209017 | 0.348781205 | 208.62 | 0.9996 |
| `scales_only_e2` | 0.580171330 | 0.348786761 | 202.51 | 0.9993 |
| `scales_only_e4` | 0.580066548 | 0.348768378 | 191.46 | 0.9993 |
| `scales_only_e8` | 0.579793557 | 0.348645303 | 173.88 | 0.9967 |
| `metric_only_e1` | 0.579831723 | 0.348626540 | 210.22 | 0.9736 |
| `metric_only_e2` | 0.578981465 | 0.348135803 | 206.06 | 0.9363 |
| `metric_only_e4` | 0.577062298 | 0.346937012 | 195.05 | 0.8868 |
| `metric_only_e8` | 0.575435515 | 0.345881811 | 178.06 | 0.8546 |
| `metric_joint_e1` | 0.579708328 | 0.348548507 | 210.04 | 0.9667 |
| `metric_joint_e2` | 0.578750702 | 0.348323362 | 205.94 | 0.9311 |
| `metric_joint_e4` | 0.577187928 | 0.347497586 | 194.88 | 0.8824 |
| `metric_joint_e8` | 0.575093529 | 0.345984872 | 178.82 | 0.8403 |
| `student_control_e1` | 0.580075830 | 0.348687929 | 215.03 | 0.9835 |
| `student_control_e2` | 0.579927829 | 0.348896060 | 215.39 | 0.9714 |
| `student_control_e4` | 0.580228885 | 0.349112427 | 214.99 | 0.9667 |
| `student_control_e8` | 0.580270333 | 0.348898205 | 215.95 | 0.9553 |

## Candidate receipts and provenance

The [candidate receipts](candidate_receipts.json) pin each requested learned variant independently, including metrics, exact checkpoint SHA256, source commit, cloud revision and common inference artifacts. They are experimental candidates; the go-forward freeze was not changed.

**The experiment's auto-selected `selected/student.pt` is `student_control_e8`, which still has fixed score strengths 5 and 4. It is not the learned-scale or learned-metric candidate.** Use the candidate-specific paths below:

| Candidate | Cloud-relative checkpoint | SHA256 |
|---|---|---|
| scales_only | `checkpoints/scales_only_e1.pt` | `0f17e9d59c8f4504921c47d217072d492081ddc050f19eedca2328f30c0ecc19` |
| metric_only | `checkpoints/metric_only_e1.pt` | `fcca5946147cda3e6317b14c8007a18951546c355d622f2806c64c45f3a414b5` |
| metric_joint | `checkpoints/metric_joint_e1.pt` | `8c3ea38a15da3e4f73566c9ba0367a2fb2342beb0fcdf670facdbdce0a56476f` |

- Source commit: `e749a10a1ca8b84d097a287603c3e2ce0074415b`.
- Successful GitHub run [36359872005](https://github.com/pvd232/rico-rebuild/actions/runs/36359872005).
- ViperCloud revision: `ab847f81c1c3d3592205b4b2e225a61af22176fbed789c22039314b0d27e4bd9`.
- Experiment prefix: `experiments/direct_mil_learned_metric/36359872005-1/`.
- Destination: GCS bucket `mantra-mlfg-prod-uscentral1-8e7a`, provider prefix `viper`, owner `pvd232`, workspace `rico_rebuild`.
- Verified 96 cloud files, 435123491 bytes.

The original parent predictions and HOLD score replay exactly. The normalized 192D metric initialization has floating-point differences: maximum score error 4.7684e-6, coefficient error 1.4305e-6, gene-prediction error 6.8545e-7, and HOLD difference about 4.02e-9. These passed the declared initialization tolerances. All 17 saved checkpoints then replayed exactly in a fresh process (maximum replay error 0). Initialization differences are kept separate from replay errors.

Implementation: [model/training/replay](../../src/rico/experiments/direct_mil_learned_metric.py), [workflow](../../.github/workflows/direct-mil-learned-metric.yml), [publisher](../../tools/publish_learned_metric.py). Evidence: [full scores and loss histories](results.json), [preflight](preflight.json), [fresh replay](runner_verification.json), [input provenance](input_manifest.json), [checkpoint manifest](model_manifest.json), [cloud receipt](cloud_results.ref.json), [GitHub record](github_run.json).
