# Capped versus all-cell teacher fidelity diagnostics

Executed 2026-09-29 on the saved models behind the [all-cell follow-up](https://github.com/pvd232/rico-rebuild/blob/e05b0a1b42775aaaff0785c488f98856f17484f1/reports/direct_mil_gap/all_cell_followup/RESULTS.md). No parameters were fitted and the production freeze was not changed.

**Finding:** these diagnostics do not support the claim that adding cells damages teacher response fidelity. Native-bag teacher reconstruction and retrieval improve slightly. Retrieval against disjoint cell-subset targets also improves. Direct cross-subset reconstruction is essentially unchanged, with mixed representation-stability results. Student alignment is unchanged overall; a small deterioration in tracking teacher-induced donor weights is a possible transfer issue, not an established explanation of the HOLD difference. The observed HOLD drop is small and its paired uncertainty interval includes zero.

This is the newer restored-population, fully aligned branch: shared176 teacher identity, response64 inputs, teacher epoch 25, student epoch 16, student temperature 0.2 and identity-score weight 4. It is not the earlier approximately 0.579 FiLM/GenePT candidate. The matched reference is `configs/frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json` at the linked source revision.

**Matched comparison.** All variants share the same response targets, decoder, identity descriptors, FIT population and teacher initialization (123460). Each has three saved student seeds: 123460, 123461 and 123462. There are 1,427 FIT perturbations, of which 288 have more than 192 cells. Removing the cap adds 30,305 cells, increasing the included total from 172,232 to 202,537. “All/original” retains the original input normalization; “All/FIT norm” recomputes normalization over all eligible FIT cells.

All nine students reproduced their saved predictions exactly, and all three teachers reproduced their saved native-bag keys exactly. Input hashes matched across source runs. Every leave-one-out retrieval excluded its own perturbation.

**Teacher reconstruction and retrieval.** These are final evaluation-mode measurements against identical saved FIT response targets, not training-curve loss estimates. Lower MSE and higher correlation are better. Standardized coefficient MSE uses the same fixed FIT target statistics for all models.

| Metric, all 1,427 FIT perturbations | Cap 192 | All/original | All/FIT norm |
|---|---:|---:|---:|
| Direct standardized coefficient MSE | 0.514792 | 0.514372 | 0.514615 |
| Direct coefficient correlation | 0.788902 | 0.790502 | 0.790737 |
| Direct matched-gene MSE | 0.001510966 | 0.001509709 | 0.001509492 |
| Teacher LOO standardized coefficient MSE | 0.881516 | 0.881119 | 0.881232 |
| Teacher LOO coefficient correlation | 0.752778 | 0.753837 | 0.753758 |

The same direction holds on the 288 perturbations actually affected by the cap: direct standardized MSE is 0.148990 / 0.148578 / 0.148603, and retrieval MSE is 0.157204 / 0.156967 / 0.156915.

Input interventions also distinguish retraining from simply expanding an existing teacher's bags. Feeding all cells to the capped teacher slightly worsens affected-group direct MSE, from 0.148990 to 0.149476. Conversely, restricting the trained all-cell teachers to the original 192 cells worsens their direct MSE to 0.152188 and 0.152274. The trained encoder adapted to its bag regime.

**Disjoint cell-subset reproducibility.** Three deterministic random half-splits were shared across models for each of the 288 affected perturbations. Each teacher encoded half A and predicted the mean response coefficients in half B, and vice versa. Its retrieval used its native FIT donor bank, excluding itself. With the native budget, the capped teacher used at most 192 cells from each half; all-cell teachers used the entire half. A second test gave every model exactly the same maximum-192 input cells.

| Native-budget subset metric | Cap 192 | All/original | All/FIT norm |
|---|---:|---:|---:|
| Direct standardized MSE against opposite half | 0.205844 | 0.205461 | 0.205818 |
| Retrieval standardized MSE against opposite half | 0.195248 | 0.194680 | 0.194635 |
| Cosine between the two half-bag keys | 0.888282 | 0.888857 | 0.888568 |
| Standardized MSE between decoded half-bag predictions | 0.044185 | 0.045300 | 0.045982 |

Direct reconstruction differences have paired perturbation-bootstrap intervals spanning zero. Retrieval improvements have intervals below zero: All/original delta -0.000568, 95% interval [-0.000817, -0.000331]; All/FIT norm delta -0.000613, interval [-0.000885, -0.000356]. These retrieval gains persist with identical capped inputs: MSE 0.195248 / 0.194714 / 0.194669.

Stability is mixed: native half-key cosine improves slightly, but decoded predictions differ slightly more between halves. With identical capped inputs, half-key cosine is also slightly lower for the all-cell teachers (0.886895 and 0.886600). Thus this does not establish uniformly better response representation.

**Important scope:** these are disjoint cells at evaluation only. Aggregate training targets and upstream preprocessing already used all FIT cells. This is a within-training-population reproducibility diagnostic, not independent validation or biological-replicate replication. A simple input-cell-mean predictor is also recorded in the raw results as a sanity reference; its native opposite-half MSE is 0.146021 / 0.144265 / 0.144265. The learned teacher was trained for the saved aggregate targets, not specifically optimized for this half-to-half task.

**Student transfer.** The teacher-query diagnostic substitutes the live teacher key for the student query under exactly the same student scoring rule, learned identity metric and donor bank. It is a reference prediction, not a guaranteed upper bound. Donor KL is KL(teacher-query weights || student-query weights). Values below average all FIT perturbations and the three saved student seeds.

| Metric | Cap 192 | All/original | All/FIT norm |
|---|---:|---:|---:|
| Student/teacher query cosine | 0.826184 | 0.826215 | 0.826314 |
| Student standardized coefficient MSE | 0.912165 | 0.912061 | 0.912065 |
| Teacher-query standardized coefficient MSE | 0.896001 | 0.895725 | 0.895835 |
| Teacher-query to student donor KL | 0.104261 | 0.104794 | 0.104695 |
| Student versus teacher-query prediction MSE | 0.000832729 | 0.000841838 | 0.000841428 |

The small donor-KL deterioration is driven by the 1,139 perturbations with at most 192 cells. On the 288 affected perturbations, query alignment and donor KL improve, although student-versus-teacher-query prediction discrepancy increases. Shared weights and the donor bank propagate changes beyond the bags receiving additional cells. There is no simple “larger bags produce worse student alignment” explanation.

**HOLD uncertainty.** Average the three paired student-seed differences within each of 273 HOLD perturbations, then bootstrap perturbations 2,000 times. The intervals are conditional on these saved models; they do not estimate teacher-initialization uncertainty or correct for adaptive HOLD selection.

| Variant | Mean HOLD PD | Difference from capped | Paired 95% interval for difference |
|---|---:|---:|---:|
| Cap 192 | 0.589048610 | — | — |
| All/original | 0.588957025 | -0.000091585 | [-0.000376550, +0.000167781] |
| All/FIT norm | 0.588972186 | -0.000076424 | [-0.000331691, +0.000155631] |

One teacher initialization and three student seeds do not establish teacher-seed robustness. HOLD is an adaptive development set. These results neither establish a population-level degradation nor prove equivalence. They provide no evidence-based justification for inventing a cell-quality cutoff. The production freeze remains unchanged.

**Reproduction and receipt.**

- [Successful GitHub run 36540358373](https://github.com/pvd232/rico-rebuild/actions/runs/36540358373); diagnostic execution time 43.45 seconds.
- Executed source: `a9d23495757fd42a354b98e33b21424804935521`.
- [Diagnostic implementation](https://github.com/pvd232/rico-rebuild/blob/a9d23495757fd42a354b98e33b21424804935521/src/rico/experiments/direct_mil_cell_fidelity_diagnostics.py).
- [Protocol](runs/36540358373/protocol.json), [full summaries](runs/36540358373/diagnostics.json), [verification](runs/36540358373/runner_verification.json), and [receipt with every source checkpoint/input/output hash](runs/36540358373/receipt.json).
- Receipt SHA256: `ade70d95ac6ed2f68c89023619901d5fca0789050ff567b8807f9b7b5adfe530`.
- Per-perturbation teacher/student measurements, cross-subset measurements, and exact split IDs are in `runs/36540358373/`.
- Cloud prefix: `experiments/direct_mil_press_graph/36540358373/`.
- ViperCloud revision: `46438d9e613f3abd322b665b0e4c8fd63df3b3a9138ffa4f1bb97662d77f2f95`; all 12 published files verified, 9,674,509 bytes. See [cloud reference](runs/36540358373/cloud_results.ref.json).
