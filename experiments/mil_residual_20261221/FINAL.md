# Matched graph and identity comparisons

## Design recorded before training

Use the direct MIL configuration from [the mask study](MASK.md). Keep all 6,766 columns, freeze the 403 unsupported weight rows, omit teacher control conditioning, keep the original coefficient scale as a constant, and train a reconstruction head. Retain two-step process initialization. No auxiliary coordinate loss. Use the same teacher schedule, masking streams, graph edges, 0.75 residual scale and inference-only residual reliability as before. Keep the original learning-rate schedule through epoch nine and report that epoch for every MIL model, including seed 123465. Nine is the later of the two checkpoints in the previous comparison. This is exploratory work on the existing split.

| Arm | Intervention |
|---|---|
| base | Use initial proxy similarities throughout. Learn the query and donor annotation map. |
| refresh | Recompute proxy similarities, membership and weights. |
| fixed | Recompute proxy scores on the original eligible 16 neighbors. Keep gradients through those scores. |
| slow | As in fixed, with graph-specific parameters and context terms at one quarter of their original learning rates. Keep the retrieval optimizer unchanged. |
| residual | As in base, with a zero-initialized projection from the query's graph representation to donor scores. Modify only residual weights and preserve all masks. |
| control | As in base, with a frozen two-step identity fit to FIT control fractions. |
| control_residual | Apply the same trainable graph residual correction to control. |

Both control arms keep response losses out of the annotation layer. All models still predict expression responses. The control fractions are measured on perturbation-labelled cells projected onto control programs. They need not describe pre-perturbation states. The response and control arms differ in both supervision and fine-tuning. Include a frozen two-step response comparison to isolate supervision if feasible.

Also apply the two-step identity substitution to both Hopfield variants, retaining their original training recipe, seed set and amplitude adjustment. All matched epoch comparisons concern MIL. Report TUNE and HOLD side by side on the scoring host without automatic model selection. Report mean individual scores, paired differences and 95% intervals from 20,000 resamples over perturbations after averaging differences over seeds. Each fit is a single model.

## Results

The run included the frozen Response64 arm. Each cell below is the mean Pearson Δ of three individual fits. MIL used seeds 123464–123466. Hopfield used 123457–123459. The metric compares 5,000 genes within a perturbation and averages over 82 TUNE or 272 HOLD perturbations. We evaluated both splits together. No automatic rule chose a model from this table.

| Architecture | Identity and intervention | TUNE | HOLD |
|---|---|---:|---:|
| MIL | Response64, trainable, initial proxy scores | 0.667819 | 0.630275 |
| MIL | Refresh membership and scores | 0.667918 | 0.630239 |
| MIL | Update scores on fixed neighbors | 0.667969 | 0.630210 |
| MIL | Fixed neighbors, quarter graph rate | 0.668366 | 0.627968 |
| MIL | Learn a residual correction | 0.667664 | 0.630100 |
| MIL | Frozen Response64 | 0.667449 | 0.630340 |
| MIL | Frozen Control64 | 0.663203 | 0.626490 |
| MIL | Frozen Control64 with residual correction | 0.663256 | 0.626361 |
| Hopfield | Frozen Response64 | 0.653025 | 0.604963 |
| Hopfield | Frozen Control64 | 0.641421 | 0.604075 |

### What the comparisons isolate

| Paired HOLD change | Mean | 95% percentile interval |
|---|---:|---:|
| Refreshed graph minus initial scores | −0.000036 | [−0.000389, +0.000315] |
| Fixed membership minus refreshed graph | −0.000029 | [−0.000222, +0.000168] |
| Quarter rate minus original rate on fixed neighbors | −0.002242 | [−0.004152, −0.000433] |
| Residual correction minus base | −0.000175 | [−0.000344, −0.000018] |
| Frozen Response64 minus trainable Response64 | +0.000065 | [−0.000220, +0.000347] |
| Frozen Control64 minus frozen Response64 | −0.003850 | [−0.007400, −0.000649] |
| Control residual correction minus Control64 | −0.000129 | [−0.000320, +0.000059] |
| Hopfield two-step minus earlier ridge, response | −0.000037 | [−0.000244, +0.000177] |
| Hopfield two-step minus earlier ridge, control | −0.000069 | [−0.000355, +0.000186] |

The frozen pair changes the targets for the annotation map in the teacher, student and proxy graph. Both predictors learn from measured responses. The identity intervention changed MIL more than continued gradient updates to the annotation map. Slowing graph learning hurt HOLD in all three seeds despite improving the TUNE average. The correction uses a zero-initialized 64 by 128 projection of graph features onto normalized teacher keys. Its bounded log-weight change preserves excluded donors and affects only the off-basis residual. It lowered HOLD in all three seeds with either identity. None of these results tests removing the graph itself.

Intervals condition on the fits and split. They omit uncertainty from architecture exploration, training new seeds and split choice. Small differences spanning zero leave the effect unresolved. They do not establish equivalence.

### Why the previous scores differed

The [learned encoder](TWO_STEP.md) at 0.630416 and [direct reconstruction](MASK.md) at 0.629770 both initialized the annotation map with two gradient steps on FIT response coordinates and fine-tuned it. The former kept the control predictor, teacher conditioning, regularized process solve and variable projection. The latter dropped that conditioning, used two steps to initialize the process map and learned the reconstruction matrix. It retained prepared response inputs and the earlier fixed loss scale. The claim about eliminating ridge fits applies to this MIL fitting path.

In a post hoc timing check, the three direct fits reproduced the first nine epochs of their previous training histories exactly apart from elapsed time. Retaining epoch nine changed HOLD by −0.000117, +0.001890 and −0.000259 relative to epochs seven, six and eight respectively. This raised mean HOLD by 0.000505 while reducing mean TUNE by 0.000415. The remaining difference from the earlier learned model was −0.000140 [−0.000674, +0.000385]. That earlier model kept its own checkpoint policy.

### Replay and records

These were direct exploratory runs outside VIPER. The [trainer](final_fit.py) prepared a separate source tree for each fit. From the prepared workspace with these scripts installed as `arm`, save the FIT array from `work/targets_R.npz` as `final/control_fit.npy`. The trainer checks its digest. For each arm and seed run `python -m arm.final_fit work final/${arm}_${seed} "$seed" "$arm"` and write `sha256sum model.pt >model.sha` from that fit directory. On the original scoring host run `python -m arm.final_score` with the earlier step scores and joint histories in place. For each Hopfield seed run `python -m arm.final_hop "$seed"` with the prior Hopfield histories, policies and inputs. Each Hopfield fit keeps its own earlier epoch and donor policy.

The [scorer](final_score.py) checks input identities, training streams, the 403 zero rows, the frozen maps, target sources, native TUNE predictions and weight digests. The [Hopfield runner](final_hop.py) reloads each fit before scoring. We verified the private copies of 24 MIL and six Hopfield models against the score records. The [archive](archives/final.zip) contains per-perturbation scores, histories, specifications and hashes. Its SHA-256 is `d99b5d8b6ce6a7705ee9cc2dc431ccf7bcf1bb47569a0a614a388c06ef190cc5`. Weights remain outside Git. Run `python final_report.py` from this directory with NumPy to reproduce [the full paired results](final.json) from the archives.

## Post hoc check of the identity gap

The [geometry diagnostic](final_geometry.py) measures the initial identities and compares the two frozen MIL models. Reproduce the [measurements](final_geometry.json) on the scoring host with `python -m arm.final_geometry`. We explored eight descriptors after scoring. These observations use the same benchmark queries throughout.

Control64 beat Response64 in every seed for 22 of 82 TUNE and 61 of 272 HOLD perturbations. Response64 did so for 37 and 125. The correlation of the mean per-perturbation Control64 advantage with the earlier Control64 versus Response64 gap was 0.921 on TUNE and 0.899 on HOLD. This is repeatability on the same queries across training recipes.

A practical question is whether an observable feature can predict the advantage. Among queries whose closest FIT donor had higher cosine similarity under Control64, its mean advantage was +0.00131 on TUNE (43 queries) and −0.00386 on HOLD (164 queries using CUDA). One HOLD comparison differed from zero by +2.22e−16 on CUDA and −1.11e−16 on CPU. Treating it as tied gives 163 queries and −0.00388. These are subgroup means. Neither that statistic nor the relative coordinate norm reliably identified a subgroup benefiting from Control64 across splits. We did not train a router or combine model predictions.

### One remaining simplification

Let X be the centered, FIT-scaled annotation matrix and Y the centered FIT targets. For a query row x the first gradient step from zero gives a feature vector proportional to `x @ (X_fit.T @ Y)`. Standardizing each output over FIT cancels the common positive step size when the variance floor is inactive. This replaces the spectral norm calculation and second update for the identity with a cross-product. The map remains supervised, with the same response or control targets. Training rows contribute to their own map in both versions.

| Identity | Split | Mean cosine with two steps | Same nearest FIT donor | Shared fraction of top 16 |
|---|---|---:|---:|---:|
| Response64 | TUNE | 0.997968 | 74/82 | 0.950457 |
| Response64 | HOLD | 0.997991 | 253/272 | 0.948759 |
| Control64 | TUNE | 0.997972 | 75/82 | 0.947408 |
| Control64 | HOLD | 0.997847 | 246/272 | 0.927849 |

These are cosine neighbors of the inputs. The learned retrieval network can assign different weights. A single paired experiment could substitute this frozen map for the two-step map in teacher, student and proxy initialization. Keep the process initialization, all other training settings, seeds and epoch nine unchanged. This diagnostic alone provides no scores for a retrained one-step model.
