# MIL graph and identity experiments

This follow-up uses the direct runner and the same paired seeds (123464, 123465, 123466) as [the four-model comparison](FOUR.md). The reference is joint Response64 with the reliability correction to residual retrieval. Each fit remains one model. The previous four scores stay fixed.

## Decisions before training

Use the existing three-seed Response64/Response64 (RR) and Control64/Control64 (CC) models as corners of a factorial comparison. The first letter describes the annotation-based identity supplied to teacher, student and proxy graph. The second describes the supervised features for predicting control fractions. All response targets and values remain fixed. Train RC and CR to distinguish the two effects. Each arm retrains its own cell teacher. The other three arms start from the RR recipe.

* **Complement**. Project Control64 onto Response64 with a FIT intercept. Add the unexplained coordinates at their natural scale to the student and proxy identity, standardize on FIT, and keep the RR teacher identity and auxiliary predictor. The sum assumes corresponding coordinate indices can mix. It tests this particular compression of complementary information.
* **Graph**. Each of two graph layers learns 64 additional coefficients. Where both groups have evidence, a bounded node-dependent offset changes the log odds of regulatory versus established relations. Start with zero offsets. Retain all edge masks and the original within-group attention.
* **Rank8**. Train a shared rank-at-most-eight linear correction from 6,766 annotations to 64 coordinates for query and donor. Keep the RR graph and teacher fixed in design. Start at zero correction and use a tenth of the main learning rate, weight decay and a penalty of 0.01 times mean squared coordinate displacement. Scale the projection by the square root of input width. Only the linear correction has the rank bound.

Keep the previous temperature, stopping, checkpoint selection, hiding, residual scale and inference-only donor reliability. Rank the five interventions and RR on mean TUNE Pearson Δ across seeds, retaining RR on ties. Report all on HOLD once locked. Separately test replacing the reliability estimate with variance measured outside the decoder basis on FIT cells in the two original models. Choose by RR TUNE and report the same rule on CC. No combinations, seed selection or HOLD-driven changes. This is exploratory work following earlier evaluations on this split.

## Replay

Run from the original experiment workspace with this directory installed as `arm`. Use the prepared R1_100 files, the original unpatched training library in `work/sensitivity/lib`, the existing `control.pt`, and the digest-checked `work/priors.npz`. Each worker receives the existing FIT inputs, query features and TUNE truth. The scoring machine retains the HOLD outcomes. The new fits initialize the teacher from its seed, then alternate teacher and student updates as before.

1. Run `python -m arm.graph_fit work results/graph_123464 123464 graph` once per arm and seed, substituting the key, seed and arm. The five keys are `graph`, `rank8`, `complement`, `rc` and `cr`. Each invocation prepares its own library copy. Record `sha256sum model.pt >model.sha` inside each fit folder. Keep the original joint and control checkpoints alongside them.
2. Run `python -m arm.graph_noise` with the atlas-order log1p panel at `graph/y.npy` and labels in `work/axes.npz`. This reads only the FIT perturbation groups. For each group of n cells, project centered observations outside the fixed 128-column basis. Divide the sum of squared projected lengths by n(n−1) to estimate the noise energy of the sample mean. Divide that quantity by the squared length of the projected global-control response, subtract from one, and clamp to [0.05, 1]. The calculation treats the control mean as fixed and cells within a perturbation as independent. A floor value means the estimated noise accounts for at least 95% of measured energy. It does not establish absence of a biological response.
3. Put the generated library from a graph run first on `PYTHONPATH`. Run `python -m arm.graph_score tune` and then `python -m arm.graph_score hold`. Both check all checkpoint hashes, paired minibatch and hiding streams, and saved TUNE predictions. The second process reproduces the decision record before loading HOLD. The reliability weight changes only the residual contribution. Multiply each donor probability by its reliability, normalize across the existing donor support, then apply the same 0.75 residual coefficient.

## Graph correction before HOLD

The first graph implementation added the offset to a relation-share logit that the affine gene path bypasses. Both new vectors stayed exactly zero. The runtime check blocked the TUNE lock and HOLD evaluation. Treat that run as an implementation check. The corrected version scales the direction supplied to the two affine terms by 1 + tanh(layer-normalized target · learned vector) when both relation groups exist. A zero vector recovers the original scale of one. Check both layer norms at replay and report the corrected fit. Keep the other four interventions unchanged.

## Diagnostics

All 194 shared state tensors matched the corresponding RR checkpoint exactly for each seed in the inactive graph check. Both added vectors had zero norm in every fit. The failed check is retained separately. The three corrected fits use the original L4 after the temporary worker account lacked permission to change instance metadata. The private library for replay must be generated by the corrected graph runner.

The learned annotation correction attained numerical rank eight on FIT in all three fits. Its root mean squared displacement was 0.002352, 0.002965 and 0.002735 across FIT coordinates, where the original coordinates have unit RMS. On TUNE the displacements were 0.001624, 0.001623 and 0.001535. This particular scaling barely changed the identity. The experiment cannot settle how a larger update, or a fully learned replacement for the response-supervised ridge, would perform.

The noise calculation recovered a common control vector to within 1.15 × 10⁻⁷ across all 1,703 FIT perturbations and 239,844 cells. Mean estimated reliability fell from 0.7733 to 0.1313. Of the 1,703 donors, 857 hit the 0.05 floor. The new weight correlated 0.387 with the old weight and 0.532 with the number of cells. Renormalizing after multiplying by reliability preserves total residual mass. It redistributes that mass toward donors with better estimated signal, which can also favor larger groups. This comparison changes both the measurement space and the source cells used to estimate variability.

## Results

The residual reliability rule selected on Response64 TUNE improved both identities in every seed on both splits. It changes inference only. These are means of individual-model scores. No predictions were ensembled. The architecture and reliability comparisons were separate. We did not train or select a combination.

| Model | TUNE | HOLD | HOLD change |
|---|---:|---:|---:|
| RR reference | 0.667253 | 0.629966 | — |
| RR with residual reliability | 0.667906 | **0.630396** | +0.000430 |
| CC reference | 0.663507 | 0.626572 | — |
| CC with residual reliability | 0.664135 | **0.627072** | +0.000500 |
| RC | 0.667137 | 0.629598 | −0.000368 |
| CR | 0.664500 | 0.627086 | −0.002880 |
| Complement | 0.666070 | 0.629034 | −0.000932 |
| Affine graph gate | 0.666959 | 0.628942 | −0.001024 |
| Rank-8 student correction | 0.667260 | 0.629967 | +0.000001 |

Changes use RR as reference except for CC with residual reliability, which uses CC. The mean changes use unrounded scores. The residual rule improved 159/272 HOLD perturbations for RR and 158/272 for CC. Paired 95% bootstrap intervals were [0.000172, 0.000697] and [0.000248, 0.000761]. These use 20,000 resamples of perturbations after averaging paired changes over the three seeds. They describe this evaluation conditional on the fitted models and do not account for repeated exploration of the benchmark.

Rank eight won the architecture comparison on TUNE by 0.000007. Its HOLD difference was about 0.0000015, with interval [−0.000005, 0.000008]. The corrected graph gate learned nonzero vectors in both layers in all seeds, with norms ranging from 0.207 to 0.286. Its HOLD difference was negative in two of three seeds. The primary identity explains more of the observed difference between RR and CC than the auxiliary control predictor in these four fits. Neither switch isolates a causal effect of the cell's original state.

For the paper, retain the existing MIL architecture and report the inference rule as a separate improvement. Keep the original four-model table as a reference. Use the same rule on both MIL identities. The Hopfield entries remain unchanged.

From the experiment directory, run `python graph_report.py` to regenerate [graph.json](graph.json) from the [score archive](archives/graph.zip). It includes the TUNE decision, per-perturbation scores, FIT reliability estimates, training histories, file digests and the inactive graph check. The three corrected graph bundles use the prefix `affine_` in the transfer hashes. The inactive runs use `graph_` in those hashes and live under `graph/inactive` in the archive. The reported graph scores use the corrected checkpoints in `results/graph_*`. Model weights remain private.
