# Direct MIL loss study — 25 September 2026

**Completed: neither registered loss revision met the +0.003 TUNE improvement criterion.** All three 64-update fits passed the declared gradient and numerical checks. No second seed was triggered, no additional loss search was run, and the retained production model is unchanged.

The baseline objective is

\[
L=\underbrace{\frac{1}{nK}\sum_{p=1}^{n}\|\widehat v_p-v_p\|_2^2}_{L_M}
+0.2\underbrace{\frac{1}{n}\sum_{p=1}^{n}[1-\rho_c(\widehat v_p,v_p)]}_{L_C}
+\underbrace{\frac{1}{n}\sum_{p=1}^{n}[1-\operatorname{cos}_8(q_p,k_p)]}_{L_I}.
\]

Here \(n=1427\) is the number of FIT perturbations, \(K=210\) is the response coefficient dimension, and \(p\) indexes a perturbation. Its predicted and observed coefficient vectors are \(\widehat v_p\) and \(v_p\); its learned student query and frozen single-cell teacher key are \(q_p\) and \(k_p\). \(L_M\), \(L_C\) and \(L_I\) denote coefficient mean squared error, coefficient correlation loss and teacher alignment loss. The function \(\rho_c\) centers each vector and divides their dot product by the product of their norms clamped below at \(10^{-8}\). The function \(\operatorname{cos}_8\) uses uncentered cosine similarity, with each vector norm clamped below at \(10^{-8}\).

Candidate A reduces only the teacher coefficient: \(L_M+0.2L_C+0.2L_I\). Candidate B replaces only the correlation coordinates: \(L_M+0.2L_G+L_I\), where

\[
L_G=\frac1n\sum_{p=1}^{n}[1-\rho_c(D\widehat v_p,Dv_p)].
\]

\(D\in\mathbb R^{5000\times210}\) is the frozen response decoder. Both sides of \(L_G\) are decoder-projected matched responses; this term excludes the additive correction and is not identical to reported global-control Pearson Delta. Coefficient correlation can change under an arbitrary coefficient sign convention while decoded responses remain unchanged; the [formal contract](direct_mil_loss_contract_2026-09-25.md) gives a concrete counterexample.

All comparisons use the early-intervention architecture, full AlphaGenome feature blocks, fixed typed graph topology, the same initialization within each seed, and the same optimizer. Single-cell teacher keys, response donor values, predicted Control64, decoder and correction remain frozen. Query and donor identity paths both receive exact gradients. The replacement graph operator preserves the real-number message-passing algebra and is qualified separately; it does not retroactively verify the earlier sparse-operator experiment.

The [qualification receipt](../../archive/reports/direct_mil_loss_qualification_2026-09-25.json) records zero repeated/fresh-instance deviation in identities, queries, coefficients and gene predictions at initialization, archived trained weights and after a discarded optimizer update. GPU and canonical NumPy PD differed by at most \(5.55\times10^{-17}\). One full-FIT update took **15.779 seconds**, peaking at **5.290 GiB** allocated GPU memory. Those disposable weights do not initialize any comparison. Qualification ran on `mantra-rico-l4-regular-2`, [Actions 36196654577](https://github.com/pvd232/rico-rebuild/actions/runs/36196654577), source `9cd8453ecb2c4d1223410214563c4f918eafa46d`.

## Completed comparison and stopping decision

Every fit used seed 123460, 64 full-FIT updates, the same initialization and frozen inputs, and eligible checkpoints 8/16/32/64. Each selected update was frozen using TUNE before HOLD scoring. HOLD remains a previously observed development set. The [TUNE-only decision receipt](../../archive/reports/loss_study/first_seed_decision.json) enforces the registered +0.003 threshold without opening HOLD scores.

| Objective | Selected update | TUNE PD | HOLD PD | TUNE change vs baseline | Replay |
|---|---:|---:|---:|---:|---|
| Baseline | 8 | 0.232530224 | 0.369077147 | +0.000000000 | Passed |
| A: teacher weight 0.2 | 8 | 0.224500423 | 0.346913440 | -0.008029801 | Passed |
| B: decoded-gene correlation | 8 | 0.232805476 | 0.369797180 | +0.000275252 | Passed |

B is the better of the two tested candidates, but its +0.000275252 TUNE effect does not meet the practical threshold. The correct stopping action is therefore to retain the study baseline and stop after three fits. Neither conditional seed-123461 fit was run. This does not replace the existing production model with this experimental baseline.

The descriptive paired HOLD effects across 273 perturbations are -0.022163708 for A, with 95% percentile interval [-0.035791962, -0.008450855], and +0.000720033 for B, with interval [-0.000050857, +0.001552960]. Each interval uses 10,000 paired resamples and seed 20260925. These describe perturbation-level variation only; they exclude seed and checkpoint-selection uncertainty and did not enter any decision. See [machine-readable observations](../../archive/reports/loss_study/diagnostics/observations.json).

## What the loss graph established

The loss is not disconnected from the trainable encoder at the observed states. Across FIT updates 0/8/32/64 and read-only TUNE updates 0/64 in each fit, every available term reaches all 131 named trainable tensors, containing 5,118,740 scalar parameters. Every recorded parameter-gradient composition gate passes, and the query/donor identity-gradient sum residual is exactly zero. This establishes observed tensor-level reach, not that every scalar entry is nonzero or that every biological input improves generalization. The frozen teacher, donor values, control predictions, decoder and correction are not optimized.

The clearest generalization failure occurs before the gene decoder. Baseline coefficient correlation increases from 0.411925 to 0.727078 on FIT, but changes from 0.427097 to 0.417371 on TUNE. TUNE coefficient RMSE improves modestly, from 0.167035 to 0.159618; response direction does not generalize correspondingly. Thus the weak global gene PD is not solely a reporting-decoder or fixed-correction artifact. The baseline response subtotal falls from 0.153883 to 0.069653 on FIT, but only from 0.142481 to 0.142004 on TUNE. These observations are in the [complete scalar curves](../../archive/reports/loss_study/diagnostics/scalar_curves.csv).

| Objective, terminal update 64 | FIT PD | TUNE PD | FIT response subtotal | TUNE response subtotal |
|---|---:|---:|---:|---:|
| Baseline | 0.467237 | 0.224796 | 0.069653 | 0.142004 |
| A: teacher weight 0.2 | 0.481541 | 0.211141 | 0.062683 | 0.148956 |
| B: decoded-gene correlation | 0.466824 | 0.229608 | 0.077633 | 0.142542 |

Response subtotals for B and the coefficient-correlation variants use different functions and must not be compared as the same absolute loss. FIT PD also includes an in-sample fitted correction, which is why the pre-decoder evidence matters.

Large teacher gradients did not identify a simple harmful imbalance. In baseline, the teacher/combined-response gradient norm ratio declines from 11.9497 at initialization to 5.8342, 2.8885 and 2.1933 at the later recorded states. Teacher/response cosines are +0.3351, +0.3732, -0.00581 and +0.1332. The teacher is not persistently opposed to response fitting in that trajectory. Lowering its weight improves terminal FIT fitting but worsens selected TUNE and HOLD. A useful regularizing constraint is a plausible interpretation, not an isolated causal finding: optimization speed and the checkpoint schedule also changed the observed trajectory.

The earlier logged TUNE maxima are disclosed rather than substituted for registered checkpoints: A reaches 0.234913 at update 5, baseline reaches 0.233912 at update 7. Those states were not eligible for selection, and their descriptive difference is about +0.001001, still below the registered threshold. The tested negative result does not establish that every smaller teacher weight is harmful under every schedule.

Decoded-gene correlation addresses a real coefficient-basis convention issue, but not the observed performance gap under this schedule. At the identical initialization its correlation gradient has cosine +0.948660 with the FIT gene-PD-loss gradient, versus +0.918668 for coefficient correlation. Improving that individual same-split alignment did not produce the required TUNE gain. B retains teacher weight 1.0; combining both changes was not tested. There is a late-training signal: at update 64, B has TUNE PD 0.229608 versus baseline 0.224796, a +0.004812 difference at that same update. However, both remain below their earlier selected checkpoints. This does not satisfy the registered best-checkpoint criterion, and it does not establish what a longer run would do; convergence remains untested beyond the fixed budget.

The measured gradient cosines compare terms and the PD-loss derivative on the same split and state. They are not FIT-to-TUNE gradient alignment measurements. The experiment therefore identifies FIT-specific directional fitting and rejects the two registered practical fixes, but does not isolate the underlying cause among representation, supervision, optimization or split differences. It does not establish a globally optimal loss.

## Verification and recovery

Fresh-process replay is exact for all twelve saved prediction fields across FIT/TUNE/HOLD in all three fits; all PD replay errors are zero. The original tolerances remain 1e-5 for internal predictions and 1e-6 for PD. The full-size componentwise gate's donor-omission sensitivity limitation remains explicit: its absolute tolerance can conceal small donor entries, despite exact actual recomposition. The deliberately scaled dropped-donor fixture detects the omission. No threshold was loosened.

Candidate B's original Actions run `36201625565` lost its runner after scalar update 33. Recovery Actions `36206007767` reused the original complete update-32 model/optimizer/RNG checkpoint and exact training source `25d1160588d0edfd02464fb5f9754d0144388f86`. The original observation was archived before resuming. Recomputed update 33 matches both the full evaluation dictionary and optimizer-observation dictionary exactly; states 0 through 32 are unchanged. See the [manifest-bound comparison](../../archive/reports/loss_study/recovery_comparison.json) and [execution/source receipt](../../archive/reports/loss_study/123460_B/resume_provenance.json). The interruption's precise cause is unresolved; it was not treated as a failed loss hypothesis.

The completed run IDs are baseline `36197261375`, A `36201336754`, and B recovery `36206007767` (original B `36201625565`). Cloud publication verified 39 files for baseline, 39 for A and 43 for recovered B; full tensor checkpoints remain at their recorded immutable Viper cloud snapshots. The compact original receipts are retained in the three run directories. The earlier sparse-operator intervention experiment remains explicitly unverified and is not retroactively approved by these results.

Reporting checks passed: 50 runtime/authorization schema instances, the TUNE-only decision validator, exact matched source/input/initialization checks, the resume comparison, and 37 focused decision/export tests with scoped Pyright and Ruff. The continuation [review](direct_mil_loss_execution_review_2026-09-25.md) distinguishes the original independent implementation review from later continuation reviews.

## Journal and diagnostic outputs

The [journal](direct_mil_loss_journal_2026-09-25.md) preserves chronological hypotheses, failures, recovery and decisions. The [formal contract](direct_mil_loss_contract_2026-09-25.md) contains the forward/loss equations, cached-gradient bridges, trainable-block inventory, split boundaries and computational flow diagram.

The [diagnostic directory](../../reports/loss_study/diagnostics) contains 390 split/state scalar rows, 192 optimizer-update rows, 18 gradient-checkpoint rows and 6,288 per-parameter/term rows, plus the richer original traces. Its 16 separate figures are exported as both PDF and PNG: FIT/TUNE PD trajectories, each variant's weighted FIT terms and total, FIT/TUNE response subtotal, per-term weighted parameter-gradient norms, per-term PD-gradient cosines, and teacher/response summaries. Gradient figures show only measured checkpoints; unavailable TUNE teacher/full-total quantities remain null rather than zero. The [reporting guide](loss_study/README.md) defines timing and provenance fields.

![TUNE learning curves with the registered selected checkpoints](../../archive/reports/loss_study/diagnostics/123460_tune_PD.png)

**Conclusion:** Neither registered revision improved this encoder by the declared practical TUNE threshold under the fixed schedule. The study stops after three fits, retains its baseline, and makes no production promotion. The clearest substantive finding is that FIT response-direction learning does not generalize to unseen perturbations; simple teacher downweighting worsened the selected result and changing correlation coordinates was insufficient.
