# Crossed teacher/student initialization diagnostic

**The dominant source of the observed HOLD gap is teacher initialization.** Across four matched comparisons, teacher seed123461 lowers HOLD by0.00369–0.00404 relative to123460. Moving the teacher checkpoint from epoch15 to30 lowers HOLD by0.00088–0.00105 for all four teacher/student seed pairs. Student seed123461 lowers HOLD by0.00070–0.00105 for all four teacher/checkpoint combinations.

This is a fixed 2x2x2 intervention: teacher seed, teacher epoch and student seed. Every student starts fresh, receives exactly16 epochs with identical data order, loss, initial temperature0.115, metric initialization and optimizer schedule. Both teachers were retrained from observed FIT responses within this run. No prior-predictor targets and no joint refinement were used. The two original same-seed pairings reproduced every saved epoch exactly.

| Teacher seed | Teacher epoch | Student seed | TUNE at16 | HOLD at16 |
|---|---:|---|---:|---:|
| 123460 | 15 | 123460 | 0.348403435 | 0.579629847 |
| 123460 | 15 | 123461 | 0.349469854 | 0.578790760 |
| 123460 | 30 | 123460 | 0.348029178 | 0.578576705 |
| 123460 | 30 | 123461 | 0.348524255 | 0.577877238 |
| 123461 | 15 | 123460 | 0.348221020 | 0.575762266 |
| 123461 | 15 | 123461 | 0.350117393 | 0.574848931 |
| 123461 | 30 | 123460 | 0.347088183 | 0.574886036 |
| 123461 | 30 | 123461 | 0.349649042 | 0.573834378 |

| Changed factor | Mean paired HOLD effect | Mean paired TUNE effect |
|---|---:|---:|
| Teacher seed123460 to123461 | -0.003885735 | 0.000162229 |
| Teacher epoch15 to30 | -0.000964361 | -0.000730261 |
| Student seed123460 to123461 | -0.000875887 | 0.001504682 |

The matched16-epoch corner-to-corner gap is0.00579546914645568, somewhat larger than the previously quoted difference between each run's separately selected best checkpoint. Averaging marginal changes over all six factor-intervention orders attributes this specific gap as follows; this is descriptive accounting, not an estimate of population seed variance:

| Factor | Contribution to HOLD change | Share of this observed drop |
|---|---:|---:|
| teacher_seed | -0.003908897 | 67.4% |
| teacher_epoch | -0.000987523 | 17.0% |
| student_seed | -0.000899049 | 15.5% |

Teacher checkpoint selection adds to the problem but does not explain most of it. Fixing both teachers at epoch15 still leaves a HOLD gap of0.00387–0.00394 depending on student seed. Therefore this is not resolved by merely imposing the same teacher stopping epoch.

The FIT-only teacher selector is an imperfect proxy for student generalization. For teacher seed123461, raw-key FIT LOO coefficient correlation rises from0.740166 at epoch15 to0.744405 at epoch30, yet both students have lower HOLD and TUNE with the later teacher. Teacher direct standardized coefficient MSE also improves substantially (about0.6364 to0.4422), while downstream performance declines. FIT reconstruction/retrieval can improve without creating a representation that transfers better through the descriptor student.

The split behavior also differs: student seed123461 improves TUNE in all four matched comparisons while reducing HOLD in all four. Teacher-seed change has a near-zero mean TUNE effect but an approximately−0.0039 HOLD effect. This establishes a deployment-generalization discrepancy in this setup; it does not by itself identify its biological or feature-level cause.

The crossed experiment isolates the trained teacher as the largest source of the observed sensitivity. It does not distinguish teacher-space orientation from neighborhood geometry, identity conditioning, response-specific detail or other teacher optimization effects. It also does not prove why joint refinement fails: prior joint curves showed improving FIT objectives with declining HOLD. The evidence supports stabilizing and evaluating the teacher representation before adding more joint training.

Primary results use the predetermined student epoch16. Matched epoch8 and full curves are in results.json. No checkpoint was selected by HOLD within this diagnostic. HOLD has been used repeatedly in earlier development; these results are not an untouched test. Only two teacher and two student initializations were studied, so the effect sizes should not be generalized to a population of seeds.

All40 checkpoints replayed exactly in a new process (maximum error0). All ten historical anchor comparisons across the two original curves matched exactly. All 172 cloud files were individually verified. The original frozen model pointer remains unchanged.

Executed source: `239514fcc52ff882a49dec9b12f4a5b9e182e0dd`. [GitHub run 36392816309](https://github.com/pvd232/rico-rebuild/actions/runs/36392816309). Cloud revision: `e190e4cba0300dd22009c449c2de093cffcdbd2ac07ec2f1e6a424dca648467e`. [Exact artifact receipt](receipt.json), [factor decomposition](factor_effects.json), [full results](results.json), [protocol](protocol.json), [verification](runner_verification.json).
