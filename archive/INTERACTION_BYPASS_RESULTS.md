# Interaction112 direct-input experiment results

The real input gives a modest point-estimate improvement over the matched zero control. It does not restore baseline performance. Keep the promoted baseline.

| Model | TUNE | HOLD | Selected / completed passes | Seconds to scores |
|---|---:|---:|---:|---:|
| Promoted baseline | 0.664603656 | 0.621092629 | 6 / 9 | — |
| Previous graph176 | 0.639466880 | 0.597214009 | 11 / 14 | 470.7 |
| Matched zero Interaction112 | 0.644952953 | 0.600179979 | 13 / 16 | 531.7 |
| Matched real Interaction112 | 0.649910237 | 0.603436098 | 9 / 12 | 405.6 |

Both new arms use input288, metric416, the same biological graph176 and 4,873,744 parameters. They start from exactly identical model tensors. Both stopped on the predeclared TUNE plateau rule; HOLD was opened after selection. The earlier graph176 has different input/metric dimensions and initialization, so the matched zero arm is the primary comparison.

| Comparison | TUNE delta [paired 95% CI] | HOLD delta [paired 95% CI] |
|---|---|---|
| Real minus matched zero | +0.004957 [-0.005977, +0.015248] | +0.003256 [-0.003783, +0.010341] |
| Real minus baseline | -0.014693 [-0.027869, -0.003414] | -0.017657 [-0.025119, -0.010511] |
| Zero minus baseline | -0.019651 [-0.034189, -0.006439] | -0.020913 [-0.030087, -0.012112] |

The paired HOLD interval includes zero; this run does not establish a clear final-score advantage.
Intervals use paired resampling of perturbation identities (82 TUNE, 272 HOLD), 10,000 resamples, seed20261003; they do not cover variation across training seeds.

## Interpretation
Direct Interaction112 led throughout the common training passes and reached its selected checkpoint sooner. The final point-estimate gain over the matching zero arm is much smaller than its early convergence lead. This is limited evidence for useful direct access under this training setup, not evidence that the entire earlier regression was caused by removing the direct PPI path.
Both query and retrieval receive the descriptor, and the teacher retains historical inputs. This experiment cannot distinguish improved query encoding, direct donor similarity, teacher compatibility or biological-graph information loss. It also does not isolate the effect of replacing supervised Family64 or the changed response proxies.

## Review and preservation
The explicit implementation self-review and post-run selected-checkpoint review are in INTERACTION_BYPASS_CODE_REVIEW.md. Both 23-second full-data CUDA gates passed exact matched initialization, Family64/hidden-response isolation, zero-arm interaction poison invariance, independent real query/retrieval effects, gradient/optimizer checks, fixed decoder basis and strict replay.
Actual training initialization hash: 79c285cd0b1b0a8d219dd5278de70c02a010cdb6ad6e6587bf9513b72023b940. Both arms share the exact first 37 teacher epochs and common minibatch/hidden-donor streams; all 34 available baseline teacher epochs match as well. Selected epochs are the recorded TUNE maxima and saved prediction scores were independently recomputed.
Selected checkpoints were inspected after training: student weight [256,288], annotation state [6757,176], metric [416,416], and the correct arm in serialized Architecture.
Both runs printed and saved selected TUNE/HOLD before ViperCloud construction. Both cloud artifact sets and publication receipts are verified, including inputs, frozen biological sources, selected models, snapshots and predictions. JSON receipts are checked into each report directory. Both Actions jobs succeeded. No independent confirmation or native VIPER stage verification is claimed.

Launch commit: d21ba5ca7c2fc608cd2d6321461b4e0a9835c912

Actions: https://github.com/pvd232/rico-rebuild/actions/runs/37177272257

Draft PR: https://github.com/pvd232/rico-rebuild/pull/11
