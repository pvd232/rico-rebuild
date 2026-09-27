# Retrieval plus residual correction: negative ablation

The frozen F+C FiLM + original spectral-G model remains the go-forward at HOLD PearsonDelta **0.5802341478686899**. None of the four continuation arms improved it. The jointly trained correction reduced FIT response loss but worsened HOLD and TUNE; removing the explicit Family64 similarity term also hurt.

This is a single-seed, eight-epoch warm-start experiment, not a general rejection of direct prediction or retrieval-plus-decoder architectures. No predictions or checkpoint weights were averaged.

## Matched comparison

All trained arms started from the same frozen epoch-17 student. Each learned a positive retrieval temperature initialized to 0.2. The two factors were explicit Family64 score weight (4 or 0) and a learned residual coefficient head (present or absent). Best observed HOLD among extra epochs 1, 2, 4 and 8 is shown per trained arm; TUNE is diagnostic.

| Configuration | Extra epochs | HOLD | TUNE | HOLD of retrieval alone at same checkpoint |
|---|---:|---:|---:|---:|
| Original frozen model | 0 | **0.580234** | 0.348764 | 0.580234 |
| Family4, retrieval continuation control | 4 | 0.580155 | 0.349133 | 0.580155 |
| Family0, retrieval | 8 | 0.552009 | 0.329882 | 0.552009 |
| Family4, retrieval + correction | 1 | 0.566202 | 0.339467 | 0.580082 |
| Family0, retrieval + correction | 4 | 0.542274 | 0.323346 | 0.547175 |

Immediate Family64-score removal, before any adaptation, scored HOLD 0.542147 and TUNE 0.322726. Eight epochs of retrieval-only adaptation recovered to 0.552009, still below the freeze. Family0 removes only the explicit cosine score: Family64 remains an input descriptor to the original student.

## What the experiment implements

The single student returns a normalized query. Its cosine similarities to frozen teacher keys, divided by learned temperature, are added to the optional Family64 cosine term and softmaxed into weights over raw FIT coefficient vectors. The retrieved 210D vector is then corrected by a new head conditioned on the query and the retrieved vector:

`concat(q128, standardize_FIT(retrieved210)) -> Linear(338,128) -> SiLU -> LayerNorm -> Linear(128,210)`

The last layer starts at zero. Its output is multiplied by the FIT coefficient standard deviation, then added to the retrieved coefficients. This is a new student residual head; the frozen teacher decoder is not reused. The resulting coefficient vector goes through the unchanged gene decoder and control-shift readout.

The graph/student, correction head and retrieval temperature are jointly trained on FIT. Teacher, donor keys/values, descriptors, graph topology, decoder, predicted controls, gain 1.1, ridge penalty 1,000,000 and scoring population stay fixed. The [protocol](../direct_mil_retrieval_residual_protocol_2026-09-27.md) specifies loss weights, initialization, optimizer and input exclusions.

## Interpretation and training behavior

- The clearest diagnostic is within the Family4 residual checkpoint: its retrieval component scores 0.580082, while adding its correction produces 0.566202. The loss is therefore attributable to the learned correction at inference, rather than requiring a collapse of retrieval geometry.
- The Family4 correction grows with training. Its mean coefficient norm relative to the retrieved norm rises from 0.0951 at epoch 1 to 0.1744 at epoch 8. HOLD falls from 0.566202 to 0.549719, while its FIT response loss falls from 0.07523 to 0.06285. That pattern is consistent with poor generalization of the correction.
- At the best Family0 residual checkpoint, correction-to-retrieval norm is 0.4034. Its final HOLD 0.542274 is worse than the same checkpoint's retrieval-only 0.547175.
- Removing the Family64 term makes retrieval substantially more diffuse: effective donor count is about 645 at the best Family0 retrieval checkpoint, versus 202 for the matched Family4 retrieval control and 215 for the frozen model. This is a diagnostic association, not proof of the sole cause.

No additional tuning was performed after this panel. HOLD was used to compare checkpoints and is a repeatedly used development criterion; this is not an independent-test or multi-seed result. The family-free retrieval arm was still improving at epoch 8, so the panel does not establish its converged ceiling.

## All evaluated checkpoints

| Configuration | HOLD | TUNE | Retrieval-only HOLD | Temperature |
|---|---:|---:|---:|---:|
| `frozen_e0` | 0.580234148 | 0.348764106 | 0.580234148 | 0.200000 |
| `drop_family_untrained_e0` | 0.542147390 | 0.322726294 | 0.542147390 | 0.200000 |
| `family4_retrieval_e1` | 0.580067451 | 0.348700089 | 0.580067451 | 0.197611 |
| `family4_retrieval_e2` | 0.579900977 | 0.348914318 | 0.579900977 | 0.195260 |
| `family4_retrieval_e4` | 0.580155010 | 0.349133171 | 0.580155010 | 0.190720 |
| `family4_retrieval_e8` | 0.580036252 | 0.348837206 | 0.580036252 | 0.182052 |
| `family0_retrieval_e1` | 0.544889660 | 0.324750386 | 0.544889660 | 0.197623 |
| `family0_retrieval_e2` | 0.546283433 | 0.326017812 | 0.546283433 | 0.195277 |
| `family0_retrieval_e4` | 0.548825299 | 0.327803988 | 0.548825299 | 0.190704 |
| `family0_retrieval_e8` | 0.552009234 | 0.329881704 | 0.552009234 | 0.181777 |
| `family4_residual_e1` | 0.566201763 | 0.339467276 | 0.580081650 | 0.197773 |
| `family4_residual_e2` | 0.561696827 | 0.335435976 | 0.579869287 | 0.195819 |
| `family4_residual_e4` | 0.560468309 | 0.335276409 | 0.580082308 | 0.192384 |
| `family4_residual_e8` | 0.549718621 | 0.328851678 | 0.580039419 | 0.185785 |
| `family0_residual_e1` | 0.538277113 | 0.321192847 | 0.544450649 | 0.197740 |
| `family0_residual_e2` | 0.536395542 | 0.319736409 | 0.545290501 | 0.195642 |
| `family0_residual_e4` | 0.542273677 | 0.323346388 | 0.547175321 | 0.191680 |
| `family0_residual_e8` | 0.535066370 | 0.319286345 | 0.549471719 | 0.184109 |

## Verification and provenance

- GitHub run [36358868545](https://github.com/pvd232/rico-rebuild/actions/runs/36358868545) completed successfully: training, fresh-process replay and cloud publication.
- Executed source: `ec75d1334f97857353bf82628ce931aa2b8f3821`.
- [Experiment code](../../src/rico/experiments/direct_mil_retrieval_residual.py), [workflow](../../.github/workflows/direct-mil-retrieval-residual.yml), [cloud publisher](../../tools/publish_retrieval_residual.py).
- Preflight verified input hashes, zero correction equivalence, zero self-donor weight and nonzero finite gradients through encoder, correction head and temperature.
- Fresh-process replay matched saved predictions and diagnostics exactly for all 18 new-wrapper checkpoints. The reported overall maximum error of 9.54e-7 includes comparison with the historical parent implementation: wrapper versus original coefficients differ by at most 9.54e-7 and the HOLD score by 1.65e-10. These are distinct checks; the original canonical score is retained.
- All 97 cloud files were verified (391343622 bytes), including checkpoints, inference context, evaluation arrays and source.
- ViperCloud revision: `61df056ef8aaf2fe41342bc3c4c09a272830055b7048fa4bc3c2dfc56555c951`.
- ViperCloud experiment prefix: `experiments/direct_mil_retrieval_residual/36358868545-1/`.
- Cloud location: bucket `mantra-mlfg-prod-uscentral1-8e7a`, provider prefix `viper`, owner `pvd232`, workspace `rico_rebuild`.

Machine-readable evidence: [results and training history](results.json), [protocol](protocol.json), [preflight](preflight.json), [replay](runner_verification.json), [input provenance](input_manifest.json), [checkpoint hashes](model_manifest.json), [cloud receipt](cloud_results.ref.json), and [GitHub run](github_run.json).

The ablation output includes a selected wrapper checkpoint for reproducibility; it selects the unchanged frozen baseline. It is not a new production freeze. The authoritative [go-forward pointer](../../configs/direct_mil_go_forward.json) and [original frozen receipt](../../configs/frozen_direct_mil_fc_spectral_film_single_058_candidate_2026-09-27.json) remain unchanged.
