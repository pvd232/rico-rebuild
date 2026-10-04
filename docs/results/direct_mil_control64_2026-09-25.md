Adding predicted Control64 to the current student was essentially neutral. Mean HOLD rose from 0.574701001 to 0.574710274, a difference of **0.000009273**. TUNE improved by 0.000051357 and won in all three matched seeds, satisfying the predeclared experimental eligibility rule, but the HOLD interval includes zero. This is not evidence of a practically useful performance gain or progress to 0.62.

| Student | Mean TUNE Pearson Delta | Mean HOLD Pearson Delta |
|---|---:|---:|
| Current Family64 + PPI112 student | 0.347806268 | 0.574701001 |
| Same student + predicted Control64 | 0.347857625 | 0.574710274 |

The paired crossed seed/perturbation bootstrap 95% HOLD interval is **[-0.000072514, +0.000085869]**. HOLD improves in two of three seeds. The fixed canonical seed 123460 scores TUNE 0.348053013 / HOLD 0.574771544, versus baseline 0.347988726 / 0.574751385. No production model was promoted.

The comparison used exactly three fresh fits at the existing 16-epoch budget and replayed the three saved aligned-legacy controls. Teacher keys, donor coefficients, decoder, control correction, Family64 cosine, optimizer and minibatch seeds stayed fixed. Raw predicted `cluster_probability_*` vectors were appended on every split, producing 240 input coordinates. No observed control was given to the student, and no tiny-standard-deviation normalization was applied to the probabilities.

Original first-layer columns and every later parameter were copied exactly at initialization; the 64 new columns started at zero. Initial queries matched the baseline, and the new columns had nonzero gradients. During training their maximum observed first-batch gradient norms were 0.00304–0.00424 and their final weight norms 4.28–4.39. Thus the added path learned parameters; its small score change is not explained by a disconnected input. All six saved models passed fresh-process prediction replay with maximum absolute error **0.0**.

Control64 is currently a deterministic, supervised transformation of Family64, which the legacy student already receives. These results are consistent with redundancy but do not establish it as the sole cause: this experiment tests raw probabilities, one injection point, and the fixed training budget. FIT probabilities and their upstream Family64 remain in-sample. This was a matched engineering ablation, not a cross-fitted transfer test. The later external-feature graph student may use Control64 differently because it will not have the direct Family64 input; that question is not answered by this comparison.

Independent code review approved every trainer and workflow line, checked 14 input/source identities and 3 comparator checkpoint identities, and tested rejection of missing/changed dependencies and invalid probability inputs. The numerical initializer/gradient fixture passed before publication. Source commit: `7cc16cd7effdc234704b54757e24843825c4bf1c`. Review: `direct_mil_control64_review_2026-09-25.md`.

[Actions run 36171148923](https://github.com/pvd232/rico-rebuild/actions/runs/36171148923), job 108190707740, succeeded on **mantra-rico-l4-regular-2**. Viper revision `fdfceea80cbbb00eebb2b7ce3eabe8edc3b8947291638cb42f932950a10d48d1` contains **48 verified files / 160,332,589 bytes**, under `experiments/direct_mil_press_graph/36171148923/`. The accompanying JSON includes selection, all seed scores, input diagnostics, initialization checks and fresh-process/cloud receipts. HOLD is a repeatedly observed development set; the interval is descriptive and excludes model-selection uncertainty.
