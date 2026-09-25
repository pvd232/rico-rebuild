# Architecture sweep score diagnosis

Checked 2026-09-25T16:17:04.849059+00:00.

## Execution status

Architecture run 36155644456: {'failed': 0, 'completed': 4, 'active': 1, 'queued': 17, 'total_jobs': 22}. Companion 36156641817: {'failed': 0, 'completed': 2, 'active': 0, 'queued': 8, 'total_jobs': 10}.
Neither architecture campaign had a failed job at this check. Queued jobs are not failures. The concern is prediction quality.

## Controlled finding: the new training/readout recipe loses without a graph

Run **36159375774** brought forward the six originally registered fixed-identity controls on the idle second L4. It used the original campaign code at `c38724e05cc2cc8d528ee181d7a1925064e57c49` and restored hash-identical prepared data from Viper Cloud. All six fits, twelve prediction replays and cloud publication completed. No incumbent files or running campaign definitions were changed.

| Model | Mean TUNE PD | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|
| Frozen recovered incumbent | 0.336876692 | 0.571169511 | 0.570609208 |
| Same clean Family64, new training/readout recipe a | 0.341140823 | 0.558775570 | 0.561003168 |
| Same clean Family64, new training/readout recipe b | 0.340517232 | 0.561559067 | 0.560060804 |

Recipe a is selected by mean TUNE within these two controls. Relative to the incumbent it loses **0.009606039 mean HOLD PD** despite increasing mean TUNE. This localizes a material loss to the combined training/retrieval recipe, without any learned biological identity or graph. It does not isolate loss function from batching, scheduling, optimization, temperature or numerical-profile changes.

The incumbent uses coefficient-neighborhood donor KL and a TUNE-selected adaptive retrieval policy. The architecture runner instead optimizes correlation plus gene-standardized MSE, uses minibatches and a cosine learning-rate schedule, and learns one global retrieval temperature. Raw-identity versus new-representation contrasts must therefore be made within a matched recipe, not interpreted directly against the incumbent as a pure graph effect.

For canonical seed 123457 under recipe b, fixed clean Family64 gives HOLD 0.561559067; the new heterogeneous identity without AlphaGenome gives 0.547932633. There is an additional representation-path loss in this comparison; it is not an isolated topology test.

## Signed-only decoder capacity

The readout mask reaches **1,574 of 5,000 output genes**. The other **3,426** matched-response outputs are fixed to their FIT mean; the unchanged predicted gene shift is added afterward. The covered genes contain **39.8134%** of FIT response variation energy after subtracting the per-gene FIT mean. Thus **60.1866%** lies outside the adjustable output coordinates. This is an expressivity restriction, not a fitted noise estimate or a numerical upper bound on Pearson correlation.

The TUNE-leading no-AlphaGenome signed-only canonical model has TUNE 0.239049158 and HOLD 0.399275951. Its mean correlation to the mean-plus-shift baseline is 0.943563. The completed no-AlphaGenome coupled decoder with 32 free programs reaches 0.506060728 HOLD; it removes the strict mean-only limitation but still does not match the incumbent. These are interim single-seed comparisons, not final architecture selection.

The signed regulator role is available for 71 FIT, 9 TUNE and 16 HOLD perturbations. Other perturbations use learned unconstrained regulator-activity initiation, not a demonstrated signed upstream mechanism.

## AlphaGenome and representation diagnostics

The original AlphaGenome tracks cover all 2,057 benchmark perturbations but only 2,057 of the 18,455 context nodes (11.146%). Missing context rows are masked, not imputed with new AlphaGenome outputs. This is not a missing-query-artifact problem. Sparse context coverage limits the interpretation of the rich-neighbor experiment; it does not by itself explain the observed score changes.

The matched heterogeneous-retrieval recipe-b canonical scores are HOLD 0.547932633 (off), 0.526651698 (TF), and 0.520040635 (multimodal). All three completed and replayed. They do not establish that AlphaGenome lacks useful information under other representations or recipes.

A deterministic CPU audit of the existing checkpoints used a fixed random 256-FIT-perturbation sample with self donors excluded. The incumbent FIT global PD is 0.428498 and the no-AlphaGenome heterogeneous retrieval model is 0.425973. The graph identities have effective rank about 38/64 rather than rank-one collapse. Training loss decreases while TUNE saturates. These observations do not indicate a wholesale optimizer failure, although they do not establish convergence. The diagnostic is separate from CUDA benchmark replay.

## Consequence

The controls should have preceded the large architecture queue. A meaningful next identity comparison must preserve the recovered coefficient-neighborhood teacher, Hopfield adapter/readout and fixed priors, changing only the representation; new loss and generative-decoder comparisons must remain separate. Signed-only models are restricted mechanism controls, not full-coverage competitors. No architecture or source should be declared generally ineffective from the current unmatched comparison.

The full sweep continues under its original immutable commits. No output ensembling, new default promotion or incumbent modification occurred. The recovered single-checkpoint 0.571169511 model remains protected in Viper Cloud. HOLD is repeatedly inspected developmental evidence, not an untouched test.

## Evidence

- CPU checkpoint and coverage audit: `provenance/architecture_sweep_clean_v2/score_diagnosis/diagnostics.json`.
- Six fixed-identity controls: `provenance/architecture_sweep_clean_v2/score_diagnosis/fixed_identity_controls.json`.
- Verified cloud output: `provenance/architecture_sweep_clean_v2/score_diagnosis/controls_cloud.ref.json`.
- Timestamped Actions state: `provenance/architecture_sweep_clean_v2/score_diagnosis/job_status.json`.
