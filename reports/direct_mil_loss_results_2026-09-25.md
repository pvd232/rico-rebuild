# Direct MIL loss study — 25 September 2026

**Status: numerical qualification passed; training comparisons are pending.** The retained best model has not been replaced. This report will record measured outcomes without treating the earlier AG and graph lesion effects as evidence that a new objective already improves prediction.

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

The [qualification receipt](direct_mil_loss_qualification_2026-09-25.json) records zero repeated/fresh-instance deviation in identities, queries, coefficients and gene predictions at initialization, archived trained weights and after a discarded optimizer update. GPU and canonical NumPy PD differed by at most \(5.55\times10^{-17}\). One full-FIT update took **15.779 seconds**, peaking at **5.290 GiB** allocated GPU memory. Those disposable weights do not initialize any comparison. Qualification ran on `mantra-rico-l4-regular-2`, [Actions 36196654577](https://github.com/pvd232/rico-rebuild/actions/runs/36196654577), source `9cd8453ecb2c4d1223410214563c4f918eafa46d`.

Each fit has 64 full-FIT optimizer updates, with selectable checkpoints at 8, 16, 32 and 64. These are not historical minibatch epochs. Raw and weighted scalar terms are observed on every update; complete FIT parameter-gradient diagnostics occur at 0, 8, 32 and 64, with read-only TUNE derivatives at 0 and 64. TUNE teacher keys do not exist in the pinned inputs, so TUNE teacher loss and full total are unavailable. TUNE response losses use their own query-row count and are never applied by the optimizer.

| Seed | Variant | Selected update | TUNE PD | HOLD PD | TUNE change versus matched baseline | Verification |
|---|---|---:|---:|---:|---:|---|
| 123460 | Baseline | Pending | Pending | Pending | Reference | Pending |
| 123460 | A: teacher weight 0.2 | Pending | Pending | Pending | Pending | Pending |
| 123460 | B: projected gene correlation | Pending | Pending | Pending | Pending | Pending |
| 123461 | Baseline, conditional confirmation | Not triggered | Not run | Not run | Reference | Not run |
| 123461 | Selected candidate, conditional confirmation | Not triggered | Not run | Not run | Not run | Not run |

First-seed candidates are fixed in advance. A TUNE improvement of at least **0.003** triggers the two confirmation fits; otherwise the study ends after three fits. A positive conclusion requires this improvement on both matched seeds and successful numerical checks. Selection uses TUNE only. HOLD is reported after each saved TUNE selection and successful replay; it remains a previously observed development set and does not determine the next candidate or confirmation. Numerical or gradient-contract failure stops the comparison for a documented repair or bounded failure conclusion. At most five fits are included.

At baseline initialization, the weighted full-parameter gradient norms are 0.0389794 for MSE, 0.131837 for coefficient correlation and 1.928813 for teacher alignment. The combined response-gradient norm is 0.161411, making the teacher norm 11.9497 times larger. Their cosine is +0.33513, so the larger teacher gradient is positively aligned with the combined response gradient at this state. Its signed projection share along the total gradient is 0.967035; this is not a fraction of predictive performance. These are step-0 observations from [baseline Actions 36197261375](https://github.com/pvd232/rico-rebuild/actions/runs/36197261375), source 283a30a, before any optimizer update.

The current gradient observations below concern initialization only. Later checkpoints, learning curves and all performance comparisons remain pending.

| Diagnostic question | Required evidence | Observation |
|---|---|---|
| Does each loss reach the intended model blocks? | Named-parameter connectivity, nonzero entries and gradient norms; explicit frozen boundaries | Pending |
| Are weighted terms composing correctly? | Separate-term versus joint gradient residuals and intentionally omitted-donor counterexample | Step 0: maximum absolute residual 1.40676e−6 on FIT and 2.53656e−7 on TUNE; both pass |
| Does teacher alignment dominate or conflict? | Weighted norms, pairwise cosines and signed projections across updates and parameter blocks | Step 0: teacher/response norm ratio 11.9497; cosine +0.33513; persistence and block localization pending |
| Does the response objective align with PD? | FIT/TUNE response curves and read-only parameter-gradient alignment with global gene PD loss | Step 0: FIT coefficient correlation versus PD-loss cosine +0.918668; FIT total +0.447166; TUNE response subtotal +0.936308 |
| Does a revision improve transfer? | TUNE-selected matched comparisons, post-selection HOLD and conditional second-seed confirmation | Pending |

Gradient scale is not equivalent to harmful dominance. A negative cosine describes local opposition at the measured state, not proof that removing a term improves generalization. The diagnostic “global gene PD loss” means one minus reported gene PD; its gradient is never applied. FIT PD and its derivative include an in-sample fitted correction and must be interpreted accordingly. Signed gradient projections are not percentages of predictive performance. AdamW moments, clipping and decoupled weight decay prevent a unique additive attribution of actual parameter movement to the separate losses.

The final conclusion is pending. It will identify the best tested objective, numerical/replay status, observed transfer effect and remaining limitations. A negative result applies to these three objectives, this architecture and this budget; a positive result does not establish a global optimum or automatically replace the retained production model. Exact review findings and chronological decisions are recorded in the [journal](direct_mil_loss_journal_2026-09-25.md), with field semantics in the [report schema](direct_mil_loss_report.schema.json).

Plot specification for the completed report: produce a static three-panel learning-curve figure from `history.json`, with completed full-FIT updates on the shared horizontal axis. Panel 1 shows the valid FIT weighted total; panel 2 shows the explicitly labeled response subtotal on FIT and TUNE; panel 3 shows FIT and TUNE gene PD. Use one color per variant, solid FIT and dashed TUNE lines, common comparable vertical ranges within each panel, and markers at the TUNE-selected checkpoints. Keep the TUNE teacher term absent rather than plotting zero. The second seed, if run, receives its own figure rather than being averaged into the first.

For a second compact diagnostic figure, use the selected trace checkpoints to plot weighted full-parameter gradient norms by term on a log scale, and term-versus-PD-gradient cosine on a linear scale from −1 to 1. Distinguish unavailable/zero-gradient cosines from zero-valued cosines. Show no smoothed curves between the four measured gradient checkpoints. Add one parameter-block heatmap only if it resolves a specific observed localization; do not substitute dozens of parameter traces for an interpreted finding. Export the actual figures as PDF and PNG with source report paths, split, variant, seed and gradient timing in their captions.
