# KL-regularized unified metric: stable baseline-level candidate

The joint unified-metric/student model with KL weight1 reaches HOLD **0.5802621806898725**, TUNE **0.3490109705650525**, after four additional epochs (21 total student epochs). It preserves the original frozen model's performance while deploying a single learned 192D retrieval metric in place of the separate fixed Family64 cosine score.

The +0.0000280328 HOLD difference from the original freeze is not evidence of a meaningful performance gain. The original-scorer continuation control reached 0.5802703331, which is 0.0000081524 higher. The useful result is stabilization and inference unification. The original authoritative freeze/pointer is unchanged; this verified candidate is pinned separately.

## Best observed checkpoints

Best HOLD among extra epochs1/2/4/8 is shown per arm. Prior controls are reused from independently verified run36359872005 after exact source/input checks; they were not retrained in this run.

| Configuration | Additional epochs | HOLD | TUNE |
|---|---:|---:|---:|
| Original freeze | 0 | 0.580234148 | 0.348764106 |
| Learned score strengths, prior run | 1 | 0.580209017 | 0.348781205 |
| Original scorer continuation, prior run | 8 | 0.580270333 | 0.348898205 |
| Unified metric with matrix penalty, prior run | 1 | 0.579831723 | 0.348626540 |
| Joint unified metric with matrix penalty, prior run | 1 | 0.579708328 | 0.348548507 |
| Unified metric, KL0.1, student frozen | 1 | 0.579938259 | 0.348635977 |
| Unified metric, KL1, student frozen | 2 | 0.580220087 | 0.348770418 |
| Joint unified metric, KL0.1 | 1 | 0.579853990 | 0.348604836 |
| **Joint unified metric, KL1** | 4 | 0.580262181 | 0.349010971 |

## What changed and why it matters

The only experimental change is the regularizer: replace 0.1*||W-W0||F^2/||W0||F^2 with lambda*KL(reference donor probabilities || learned donor probabilities), for lambda0.1 or1. All original response and identity losses, optimizer settings, batches, initial weights, descriptors, graph, teacher/key/value memory, control readout and scoring population remain fixed.

The reference is generated once from the frozen epoch17 student on FIT with self-donors excluded. It stays detached throughout training. It is not used in the deployed forward pass. Both query and donor inputs pass through the same live learned projection, and both paths receive gradients. The decoder still reads a convex combination of the fixed raw210D donor values. No ensemble or coefficient correction is introduced.

The original scorer survives as an initialization and training prior. This experiment does not show the model independently discovering the biological geometry from scratch. Family64 remains an input descriptor, and its upstream construction is unchanged. What is removed at inference is the separate fixed-strength Family64 cosine logit.

## Learning behavior

The stronger donor-distribution penalty prevents the earlier drift. At eight epochs:

| Training mode | Previous matrix penalty HOLD | KL0.1 HOLD | KL1 HOLD |
|---|---:|---:|---:|
| Student frozen | 0.575435515 | 0.579337775 | 0.580181382 |
| Student trained jointly | 0.575093529 | 0.579418674 | 0.580203496 |

For joint KL1, HOLD across epochs1/2/4/8 is **0.580106, 0.580256, 0.580262, 0.580203**. The first-to-fourth-epoch FIT response loss decreases from 0.078319 to 0.077879; identity loss decreases from 0.151952 to 0.145335. These are sample-weighted training-pass losses, not an independent FIT evaluation. Learning continues while HOLD stays near the starting model.

At the selected checkpoint, the projection moves 1.798% in relative Frobenius norm. Mean HOLD donor-weight total variation is 0.01514, top10 overlap with the freeze is 97.66%, and mean KL from the frozen distribution is 0.0008631. Effective donor count is 213.37 versus the frozen 215.10. Thus the learned scorer changes, but most of the useful starting neighborhood is retained. This is preservation with modest adaptation, not a demonstrated large new response geometry.

The weaker KL0.1 improves stability compared with the matrix penalty but still loses HOLD. KL1 is the supported choice within this small panel. No longer run, extra regularization sweep or other experiment was launched afterward.

## All checkpoints

| Checkpoint | HOLD | TUNE | HOLD donor-weight TV | HOLD top10 overlap |
|---|---:|---:|---:|---:|
| `frozen_e0` | 0.580234148 | 0.348764106 | 0.000000 | 1.000000 |
| `metric_only_kl01_e1` | 0.579938259 | 0.348635977 | 0.017875 | 0.976191 |
| `metric_only_kl01_e2` | 0.579715456 | 0.348401200 | 0.032325 | 0.957875 |
| `metric_only_kl01_e4` | 0.579444459 | 0.348330319 | 0.041150 | 0.948718 |
| `metric_only_kl01_e8` | 0.579337775 | 0.348194939 | 0.049988 | 0.933333 |
| `metric_only_kl1_e1` | 0.580217198 | 0.348765837 | 0.007327 | 0.991209 |
| `metric_only_kl1_e2` | 0.580220087 | 0.348770418 | 0.006441 | 0.991209 |
| `metric_only_kl1_e4` | 0.580191798 | 0.348751507 | 0.006741 | 0.992308 |
| `metric_only_kl1_e8` | 0.580181382 | 0.348752087 | 0.007409 | 0.990476 |
| `metric_joint_kl01_e1` | 0.579853990 | 0.348604836 | 0.020604 | 0.971795 |
| `metric_joint_kl01_e2` | 0.579472174 | 0.348596966 | 0.036812 | 0.950916 |
| `metric_joint_kl01_e4` | 0.579477961 | 0.348748447 | 0.046329 | 0.939194 |
| `metric_joint_kl01_e8` | 0.579418674 | 0.348399998 | 0.057054 | 0.919780 |
| `metric_joint_kl1_e1` | 0.580105606 | 0.348831681 | 0.011757 | 0.986447 |
| `metric_joint_kl1_e2` | 0.580256165 | 0.348893354 | 0.014189 | 0.974725 |
| `metric_joint_kl1_e4` | 0.580262181 | 0.349010971 | 0.015141 | 0.976557 |
| `metric_joint_kl1_e8` | 0.580203496 | 0.348849670 | 0.017911 | 0.968498 |

## Exact candidate receipt

Use [unified_metric_candidate.json](unified_metric_candidate.json) to identify the learned candidate unambiguously.

- Configuration: `metric_joint_kl1_e4`.
- Constructor: `rico.experiments.direct_mil_learned_metric.LearnedMetricStudent(device, arm="metric_joint")`. Load `payload["state_dict"]` from the checkpoint.
- Executed training source: `38b0e3be967b601da57e1504cf418764773c5794`.
- GitHub run: [36360627277](https://github.com/pvd232/rico-rebuild/actions/runs/36360627277), successful.
- Checkpoint: `experiments/direct_mil_metric_kl/36360627277-1/selected/student.pt`. It is byte-identical to `checkpoints/metric_joint_kl1_e4.pt`.
- Checkpoint SHA256: `db7ab8aeb4416bb87a0ebbb8afe906989f6db22480a8f178645f665df048f6fb`.
- ViperCloud revision: `2770745b2cd0789fdd68f1e2e675f636ab6f7da214f441ee941379f9d0bf8ab2`.
- ViperCloud destination: GCS bucket `mantra-mlfg-prod-uscentral1-8e7a`, provider prefix `viper`, owner `pvd232`, workspace `rico_rebuild`.
- All 103 cloud files verified (467878777 bytes).

## Verification and limits

Original parent predictions and score replayed exactly. The inherited 192D initialization has at most 1.4305e-6 coefficient difference due to floating-point arithmetic, within the predeclared2e-6 tolerance; initial KL is4.18e-13. The KL analytic-gradient check has maximum error8.88e-16. Excluded self-donors have zero probability and gradient; reference tensors are detached. Required gradient paths and frozen-encoder immutability checks passed.

All17 checkpoint predictions, queries, donor weights and metrics replayed exactly in a fresh process. The FIT reference bank was independently regenerated from the parent and matched exactly. Replay maximum error is0, reported separately from initialization differences.

HOLD was used for development selection and has been repeatedly inspected; TUNE is diagnostic. This is one seed, with no independent-test or statistical-improvement claim. The original freeze remains authoritative until a separate promotion decision.

Implementation: [training and KL](../../src/rico/experiments/direct_mil_metric_kl.py), [shared scorer](../../src/rico/experiments/direct_mil_learned_metric.py), [workflow](../../.github/workflows/direct-mil-metric-kl.yml), [predeclared protocol](../direct_mil_metric_kl_protocol_2026-09-27.md).

Evidence: [results and loss histories](results.json), [control results](control_results.json), [comparison contract](comparison_contract.json), [preflight](preflight.json), [replay](runner_verification.json), [checkpoint hashes](model_manifest.json), [cloud receipt](cloud_results.ref.json), [GitHub record](github_run.json).
