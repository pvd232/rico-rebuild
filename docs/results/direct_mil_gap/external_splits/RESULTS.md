# Frozen MIL on strict and expanded released splits

All scores below are three-student-seed means with one fixed teacher seed. These are not ensemble scores. No model, loss, readout or training-budget search was performed.

**Authoritative population: historical treated cells plus current 5-MAD-QC controls. All reported PD below uses this definition.**

| Training membership | FIT | Validation | Test | Mean test PD | Change from original |
|---|---:|---:|---:|---:|---:|
| Original MIL | 1427 | 357 | 273 | 0.591080484 | — |
| strict | 733 | 82 | 272 | 0.612084878 | +0.021004394 |
| expanded | 1703 | 82 | 272 | 0.614178125 | +0.023097641 |

Expanded minus strict, with identical evaluation membership: **+0.002093247 PD**.

The original frozen MIL three-student-seed mean remains 0.591080484 on its original 1427/357/273 split. Differences against that number include a change in evaluation membership. The strict-to-expanded comparison above isolates the training-membership change under the fixed recipe.

Evaluation uses RICO CP10K/log1p/global-control Pearson delta. The 82 perturbations are validation; the 272 perturbations are test. A secondary current-QC population cross-check is retained in the raw audit receipts and is not the model definition or selection target.

| Split | Student seed | Validation PD | Test PD |
|---|---:|---:|---:|
| strict | 123460 | 0.656503369 | 0.613802375 |
| strict | 123461 | 0.659323673 | 0.612926856 |
| strict | 123462 | 0.658946006 | 0.609525402 |
| expanded | 123460 | 0.654308279 | 0.612875678 |
| expanded | 123461 | 0.657061110 | 0.615581654 |
| expanded | 123462 | 0.655711071 | 0.614077043 |

Each split refits its response frame, supervised Family64, teacher and student on FIT, using only FIT donors and observed graph responses. Frozen external biological maps and graph topology are reused; the authenticated control branches are already fitted to their respective memberships. Strict leaves 970 catalog perturbations without observed responses. Expanded adds those 970 to training.

Preserved recipe: full240 FiLM, response64 teacher cells, 25 teacher epochs with fading response anchor, spectral-G/GenePT, full176 C304 learned biological balance, 20% coherent donor withholding, reconstruction loss, 16 student epochs, the frozen learning-rate schedule, response gain 1, shift ridge 10000. Grouped ridge remains upstream.

All six students and both teachers replayed exactly in fresh processes. Full artifacts and input SHA256 references are in the linked Viper snapshot. The original serving baseline was not replaced by these benchmark fits.

The CSVs contain per-perturbation errors, response magnitudes and HGNC groups. `family_error_profiles.json` provides overlapping biological-family summaries; `final_gradient_norms.json` retains relative gradient and parameter norms, block contributions, learned balance and temperatures.

[Training and replay run](https://github.com/pvd232/rico-rebuild/actions/runs/36560927982).

## Added-donor diagnosis on the authoritative population

Expanded minus strict improves 146 of 272 test perturbations and worsens 126. The benefit is concentrated in low-response perturbations; losses in stronger responses offset much of the gain.

| Test response magnitude quartile | Perturbations | Expanded minus strict PD |
|---|---:|---:|
| Q1 | 68 | +0.015976359 |
| Q2 | 68 | +0.004159366 |
| Q3 | 68 | -0.007598290 |
| Q4 | 68 | -0.004164444 |

The added 970 donors receive 39.65% of test retrieval probability. Their mean observed gene-response RMS is 0.043081, versus 0.069640 for the original 733 donors. Removing only the added donors from retrieval, while holding the expanded parameters, graph, teacher and readout fixed, reduces mean PD by 0.001226985. This is a direct inference-use diagnostic, not a retraining ablation.

The learned Family64:interaction112 scale ratio rises from about 4.48 to 9.85. Student alignment-gradient norms are about 8.3 times retrieval-gradient norms on the expanded FIT probe, versus 9.6 times on the strict probe. The loss-gradient balance therefore does not establish a new expanded-specific gradient failure. Changing FIT examples and response coordinates limit direct gradient comparisons.

These observations establish a weak-versus-strong response trade-off and confirm that the added donors are being used. They do not establish why MIL realizes a smaller pool-expansion gain than the supplied Hopfield comparison. Response-magnitude weighting and the learned biological balance are hypotheses, not proven causes.

[Diagnostic execution](https://github.com/pvd232/rico-rebuild/actions/runs/36562504324) replayed all six models exactly without retraining or selecting a new policy. Detailed receipts are in `added_donor_diagnostics/`.
