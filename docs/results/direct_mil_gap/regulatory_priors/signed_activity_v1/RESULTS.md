# Bounded signed activity: matched joint training check

The revised calibration completed **four joint updates per arm in 70.97 seconds**. The activity branch now increases its influence and learns both positive and negative gains. Correct targets beat shuffled targets on TUNE and HOLD, but the real branch still loses 0.000008 HOLD against the activity-disabled control. This establishes a functioning calibration and optimization path; predictive benefit remains unproven.

[GitHub Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/36753890153) · [checkpoint hashes and execution receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/signed_activity_v1/github_receipt.json) · [complete training diagnostics](../../../../../archive/reports/direct_mil_gap/regulatory_priors/signed_activity_v1/integration.json) · [paired differences](../../../../../archive/reports/direct_mil_gap/regulatory_priors/signed_activity_v1/comparison.json)

## What changed

The shared decoder still combines all 210 response-factor/gene-basis features and all 13 activity inputs in the same 64 hidden units, paired SiLU and one output map. The original AG heterograph, directed process/activity graph, inherited response calibration, control shift and teacher-alignment weight 1 remain in place. The backbone and activity graph optimize jointly on FIT. No residual-error target, frozen-backbone predictor, new prior source or external response supervision was introduced.

Each activity column now has a **unit direction and an explicit signed gain**. The gain replaces the column's free magnitude. Multiplying the stored direction by 100 leaves predictions unchanged, as verified by a test; the column norm cannot compensate for or bypass the gain. Gains share an L1 budget of at most 1, allowing training to distribute strength between routes. The starting directions point toward the readout's linear direction, with small distinct perpendicular components so their orientations remain learnable. This avoids assigning apparently substantial input weights to directions that barely reach the output.

Caps use only the fixed FIT input response RMS, 0.0678212. With each upstream activity channel's per-query RMS bounded by 1, unit column directions, the signed-gain budget, the paired-SiLU Lipschitz bound and output spectral norm at most 1.5, each query's entire activity-induced prediction change is bounded by **25% of that FIT reference RMS**. This is a chosen regularization budget, not a biological effect-size estimate. It does not impose a minimum contribution. The inherited linear response gains remain exactly 1; both effective decoder maps retain their spectral constraints.

The signed gains initially share 0.05 of the total budget, each starting at 0.003846. Their signs are learned from FIT during joint optimization. The initial response influence is only 0.034%, rather than forcing the earlier 50% activity pattern. No FIT response labels, TUNE outcomes or HOLD outcomes set the initialization. Existing raw activity normalization remains unchanged, so this experiment does not isolate that upstream normalization rule.

## The matched check

All three arms restart from the same reviewed AG parent, preserving its optimizer moments. They share identical initial model parameters, FIT query order, donor hiding and training RNG streams. Each sees the same 128 FIT examples in four batches of 32. Backbone learning rate is 0.0003; new activity/direction/output parameters use 0.001; the dimensionless signed gains use 0.05. These are joint updates to the full objective.

The control zeros activity input; real uses assigned targets; the null uses the saved gene permutation preserving per-query/channel input norms and coverage. FIT scores below use the fixed 128-query monitor; TUNE and HOLD cover all 82 and 272 perturbations. No endpoint or gain was selected from these scores.

| Model/readout | FIT monitor | TUNE | HOLD |
|---|---:|---:|---:|
| Activity-disabled control, before updates | 0.422651981 | 0.661985086 | 0.618682069 |
| Activity-disabled control, after 4 updates | 0.422680110 | 0.661888391 | 0.618473075 |
| Correct activity, after 4 updates | 0.422700984 | 0.661897532 | 0.618464883 |
| Shuffled activity, after 4 updates | 0.422658307 | 0.661845879 | 0.618451888 |
| Correct checkpoint with activity disabled | 0.422680076 | 0.661888514 | 0.618473081 |

Correct activity exceeds shuffled activity by **0.0000517 TUNE / 0.0000130 HOLD**. Compared with the matched disabled control, it adds 0.0000091 TUNE and loses 0.0000082 HOLD. Within the real checkpoint itself, disabling activity gives essentially the same comparison, indicating that the small difference is attributable to its activity input rather than a substantially different trained backbone. These effects are too small and the training too short to establish a robust biological gain.

## Is it learning, or merely becoming harmless?

The real mechanism's prediction RMS grows from **0.0340% to 0.5181%** of the fixed FIT reference, a factor of 15.2. Its largest query-level effect is 1.445% on FIT and 1.417% on each held-out split. All values satisfy the bound. The old diagnostic's 5% sensitivity flag remains false; that legacy threshold is recorded but is not used to force activity strength in this model.

Actual signed-gain updates cross zero. At the endpoint, five real-arm gains are negative; the remaining eight are positive. RNA-process gain grows from 0.003846 to 0.141815; distal AG ends at -0.025335. These parameters multiply newly oriented hidden directions, so their signs should not be compared directly to coefficients from the previous decoder or treated as validated biological edge effects. Every update is recorded in `gain_updates` in the integration JSON.

All activity parameter groups receive expression-loss gradients on the first update, including process-source coefficients, relation coefficients, intervention seeds and terminal gains. The real activity parameters move by norm 0.134886, the core by 0.412165 and the shared decoder by 0.322811. The branch is trainable and its influence grows. Its aggregate predictive value remains weak at this endpoint.

Maximum global gradient norm is 0.41225, with zero clipping and no nonfinite steps. Peak CUDA allocation is 11.41 GB. Effective input/output spectral norms remain near 1.062/1.006, below their 1.5 limits. Maximum inherited factor-gain error is below 9.3e-8. All checkpoints strictly reload and replay within 3e-7; the workflow independently verifies their SHA256 hashes.

## What remains unresolved

The initial large activity penalty has been replaced by a small learned contribution. Correct evidence has a small advantage over its shuffled counterpart, but has not improved HOLD over disabled activity. More updates are needed to evaluate stable learning; this check supplies no full-training result.

The matched control also exposes a separate issue: **its HOLD falls by 0.000209 during the four continuation updates**, while the additional real-activity effect is only -0.000008. Most of this check's decline from the starting model therefore occurs in the continued predictor without activity. The continuation schedule and backbone objective deserve attention alongside activity learning. The result does not justify assuming that a longer unchanged run will produce a gain, nor does it justify freezing the backbone and fitting an output residual.

## Development history and receipts

The [first implementation attempt](https://github.com/pvd232/rico-rebuild/actions/runs/36753557771) retained nearly invisible initial directions and separate conservative channel budgets. Its six-update comparison reached the 90-second process cap before the shuffled arm completed. Local geometry checks exposed the weak readout coupling. The corrected version aligns the initial directions with the readout, uses a shared gain budget, and runs four updates within the same cap. The incomplete attempt is not a completed paired accuracy experiment.

Six local tests cover the decoder and cached interventions; four decoder tests also ran on L4. Tests verify nonzero gradients, zero-gain reopening, inherited response transfer, bounded prediction change, invariance to arbitrary direction norms and state replay. The complete code is pinned at [688ee20e](https://github.com/pvd232/rico-rebuild/commit/688ee20ed3ebe42d6cfa5eab2ec74ca8860610a0).

The [Actions artifact](https://github.com/pvd232/rico-rebuild/actions/runs/36753890153/artifacts/11115432401) contains the three saved models, optimizer states, log and per-query scores, with 30-day retention. Aggregate metrics, code and hashes remain in Git. All HOLD results are repeatedly inspected development evidence. Family64 remains Joung-free and the existing response-supervision split rules are unchanged.
