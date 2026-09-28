# Student reconstruction, alignment decay, and partial teacher anchor

Both requested panels are complete. Each result is a single predictor; no checkpoint/prediction ensembles and no supervision from the rejected historical predictor. The original frozen go-forward remains unchanged.

## Matched student-objective panel

Four variants, each crossed over two fresh teacher seeds and two fresh student seeds (123460/123461). Teachers use the existing full 128D observed-response direction anchor: weight 1 through teacher epoch 5, fading linearly to 0.1 at epoch 15. Teachers are then frozen. Primary endpoint is student epoch 32; student epoch 16 is a prespecified secondary endpoint. No best-epoch selection.

| Variant | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE | Mean HOLD change |
|---|---:|---:|---:|---:|---:|
| Baseline student | 0.578696587 | 0.578265342 | 0.579190667 | 0.348985092 | +0.000000000 |
| Auxiliary reconstruction (0.1) | 0.578700869 | 0.578267421 | 0.579208248 | 0.348997137 | +0.000004282 |
| Late alignment decay (1 to 0.1) | 0.578588240 | 0.578100355 | 0.579121410 | 0.349224430 | -0.000108347 |
| Both | 0.578596244 | 0.578104406 | 0.579144276 | 0.349240215 | -0.000100344 |

Reported means summarize scores from four individual models; their predictions are never averaged. The reconstruction increment is too small in this panel to justify changing the student recipe. Late alignment decay reduces HOLD despite bringing the gradient magnitudes closer. Keep the baseline student for the subsequent anchor comparison.

The auxiliary head is a training-only linear map from 128 to 210 dimensions from the normalized student query, supervised by standardized observed FIT coefficients. Its weight is 0.1. It never contributes to inference. The late-decay schedule keeps student alignment at 1 through epoch 16, then linearly reduces it to 0.1 at epoch 32. This student alignment schedule is distinct from the teacher anchor schedule.

## Loss magnitudes and gradients

Every student epoch, including initialization, logs minibatch and full-FIT raw/weighted losses. The fixed 128-query FIT probe measures pre-clipping gradients on shared student/GNN parameters, excluding the auxiliary head and metric. These are diagnostics; scalar loss magnitudes alone do not measure influence on the representation.

| Variant / epoch | Raw alignment | Weighted alignment | Raw auxiliary MSE | Weighted auxiliary MSE | Alignment gradient norm | Auxiliary gradient norm | Response gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| reconstruct / 0 | 0.996651 | 0.996651 | 1.004936 | 0.100494 | 0.621527 | 0.002775 | 0.055188 |
| reconstruct / 16 | 0.232751 | 0.232751 | 0.975787 | 0.097579 | 0.224630 | 0.002388 | 0.021747 |
| reconstruct / 32 | 0.203880 | 0.203880 | 0.971219 | 0.097122 | 0.229326 | 0.002737 | 0.024662 |
| combined / 0 | 0.996651 | 0.996651 | 1.004936 | 0.100494 | 0.621527 | 0.002775 | 0.055188 |
| combined / 16 | 0.232751 | 0.232751 | 0.975787 | 0.097579 | 0.224630 | 0.002388 | 0.021747 |
| combined / 32 | 0.214418 | 0.021442 | 0.971181 | 0.097118 | 0.023924 | 0.002651 | 0.023429 |

At student epoch 16 the alignment gradient is about 10 times the retrieval-response gradient, but their mean cosine is about +0.329. Late decay lowers the imposed alignment gradient, yet does not improve HOLD. In the reconstruction-only arm at epoch 32, the auxiliary gradient is about 0.00274 versus response 0.02466 and alignment 0.22933; its cosine with the response gradient is approximately -0.004. The head learns modestly (standardized MSE about 1.005 to 0.971). This tests a small linear head at weight 0.1 and the existing short budget; it does not establish that all forms of reconstruction supervision are ineffective.

The raw teacher response-KL value retained in the logs is a diagnostic with zero training weight in these panels. Teacher retrieval-correlation loss is already weighted by 0.2; the standardized direct-coefficient and gene losses enter at weight 1.

In the full-anchor teacher, the raw coordinate-anchor training loss changes from 0.859 at epoch1 to 0.413 at epoch 15; the weighted loss is 0.0413 at epoch 15. Full-FIT direct standardized coefficient MSE changes from 0.976 to 0.668. The much larger drop in weighted anchor loss partly reflects its scheduled coefficient reduction.

[Student loss figure](student_auxiliary_20260928/loss_trajectories.png) · [Every-run student CSV](student_auxiliary_20260928/student_loss_trajectories.csv) · [Mean trajectories CSV](student_auxiliary_20260928/mean_student_loss_trajectories.csv) · [Teacher CSV](student_auxiliary_20260928/teacher_loss_trajectories.csv)

## Partial teacher anchor

Fresh full 128D versus partial 32D teachers, each with the same two teacher seeds, two student seeds, teacher epoch 15 budget and student epoch 32 endpoint. Student alignment remains full-strength over the entire 128D teacher key. Only the teacher response-anchor term changes: partial anchoring uses 1-cos(k[:32],u[:32]); the remaining 96 coordinates have no direct anchor gradient. The other teacher reconstruction/retrieval objectives still train all 128 coordinates. No fixed energy quota is imposed on the anchored block.

| Teacher anchor | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE |
|---|---:|---:|---:|---:|
| 128 coordinates | 0.578696587 | 0.578265342 | 0.579190667 | 0.348985092 |
| 32 coordinates | 0.576867137 | 0.575725626 | 0.577867367 | 0.347906741 |

| Anchor | Teacher seed | Student seed | HOLD at epoch 32 | TUNE at epoch 32 |
|---|---:|---:|---:|---:|
| 128 | 123460 | 123460 | 0.579008275 | 0.348598901 |
| 128 | 123460 | 123461 | 0.579190667 | 0.350021174 |
| 128 | 123461 | 123460 | 0.578265342 | 0.347583679 |
| 128 | 123461 | 123461 | 0.578322066 | 0.349736614 |
| 32 | 123460 | 123460 | 0.577867367 | 0.348349726 |
| 32 | 123460 | 123461 | 0.577708731 | 0.348770637 |
| 32 | 123461 | 123460 | 0.576166825 | 0.346742754 |
| 32 | 123461 | 123461 | 0.575725626 | 0.347763848 |

| Anchor | Teacher Gram correlation | Raw key cosine | Procrustes-aligned cosine | Mean first 32 energy fraction |
|---|---:|---:|---:|---:|
| 128 | 0.926450 | 0.824115 | 0.905419 | 0.231421 |
| 32 | 0.896100 | 0.100015 | 0.885863 | 0.125537 |

Partial 32D decreases mean HOLD by 0.001829450 and mean TUNE by 0.001078351. It loses in every matched teacher/student seed pair. The teacher-seed gaps increase from 0.000743/0.000869 to 0.001701/0.001983. It also loses at the secondary student epoch 16 endpoint.

The anchored first 32 block falls from 38.7% of key squared norm after teacher epoch 1 to 12.6% after epoch 15, compared with 23.1% for those coordinates under the full anchor at epoch 15. Its direction loss is smaller, but a cosine-only partial loss cannot enforce how much that block contributes to whole-key retrieval. The top 32 target coordinates account for 27.24% of standardized observed response energy, compared with 81.64% for 128 coordinates.

Raw across-seed key cosine drops sharply, but free rotations in the remaining 96 coordinates make that comparison insufficient by itself. Rotation-invariant Gram correlation also falls (0.92645 to 0.89610), and Procrustes-aligned agreement falls (0.90542 to 0.88586). These diagnostics support reduced consistency, without establishing that the energy shift causes the score loss. Partial anchoring does not improve teacher FIT reconstruction either: direct coefficient MSE is 0.67123 versus 0.66846; retrieval coefficient correlation is 0.73082 versus 0.73619.

Retain the full 128D fading teacher anchor and full-strength student alignment. The small auxiliary-head gain does not justify adoption. No tested modification reaches 0.58. Two teacher seeds are a small diagnostic sample; the four seed pairs are not four independent teachers. HOLD is adaptive development data, not an untouched generalization estimate.

[Teacher anchor figure](partial_anchor_20260928/teacher_anchor_trajectories.png) · [Teacher CSV](partial_anchor_20260928/teacher_loss_trajectories.csv) · [Student CSV](partial_anchor_20260928/student_loss_trajectories.csv)

## Verification and exact handoff

All 120 saved checkpoints replayed their predictions, keys, scores and saved-epoch full-FIT loss components exactly in a fresh process. Fresh initialization, frozen teachers/keys during student training, and the auxiliary head's independence from inference were checked. ViperCloud files were individually verified.

The first training workflow finished all 80 checkpoints, then stopped at a control-reproduction threshold: HOLD/TUNE differed by at most 2.82e-9, while the float epoch 32 common-reference FIT loss differed by 1.19e-7. No training was repeated and no weights, predictions or epoch logs were modified. Finalization separated score tolerance 1e-7 from FIT-loss tolerance 1e-6. Teacher keys were exactly equal to the prior controls; initial scalar loss was exact, and backward max error was 7.45e-9 under the workflow cuBLAS environment (zero in the ad-hoc audit). No specific kernel cause is claimed. These between-run differences are distinct from the exact saved-checkpoint replay.

### student_auxiliary_20260928

- Executed training source: `412742e3ebf723e0ab58612a04fc44108c2f9805`.
- [Training run](https://github.com/pvd232/rico-rebuild/actions/runs/36399465518).
- Finalization/verification source: `ae94f40384a49b9381b440f57b38e3ac93224469`; [run](https://github.com/pvd232/rico-rebuild/actions/runs/36400481931).
- Cloud revision: `9f4f541f248360b6df8e8ca0e1c63cd1e4c2a2d5cf062f601e574f4df5a20668`.
- [Receipt with all fixed-endpoint checkpoint/key hashes](student_auxiliary_20260928/receipt.json).

### partial_anchor_20260928

- Executed training source: `10aa9898e2c057dd644dff6e669ad160c4574b8a`.
- [Training run](https://github.com/pvd232/rico-rebuild/actions/runs/36400976438).
- Finalization/verification source: `10aa9898e2c057dd644dff6e669ad160c4574b8a`; [run](https://github.com/pvd232/rico-rebuild/actions/runs/36400976438).
- Cloud revision: `dd57adb4a23c89673f18916983d9902f605a18f2fa4560d6b1b73d79725764ca`.
- [Receipt with all fixed-endpoint checkpoint/key hashes](partial_anchor_20260928/receipt.json).

Both panels retain the original F+C FiLM teacher and original spectral-G student inputs. The learned shared metric and temperature are trained under the existing recipe. Targets originate from measured FIT responses; fixed biological descriptors and FIT-derived preprocessing are retained. No historical predictor outputs are training targets. The authoritative configs/direct_mil_go_forward.json is unchanged.
