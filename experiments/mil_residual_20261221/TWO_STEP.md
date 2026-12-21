# Two-step annotation encoder

## Decisions before training

This direct experiment follows [the feature diagnostic](IDENTITY.md) and [the donor reliability study](GRAPH.md). The reference is RR with FIT residual reliability. Each model is one independently trained predictor. Use the same R1_100 data, 6,766 annotations, interaction features, graph edges, 1,703 FIT donors, 82 TUNE and 272 HOLD queries, seeds 123464 through 123466 and early stopping as before. Use fresh teachers trained with the new primary identity. No previous checkpoint supplies model parameters.

For every new arm initialize a shared 64-output annotation layer by two full-batch gradient updates from zero against the centered FIT response coordinates. Use reciprocal squared spectral norm as the step size. Standardize outputs on FIT. Keep this initialization as the teacher's biological covariates. The teacher continues to learn cell pooling. In the trainable arms the query and donor features share the updated layer. The student receives gene-correlation, coefficient, alignment, reconstruction and metric losses. The residual branch remains in the training loss at 0.75. Keep the inference-only residual reliability weighting and fixed temperature exactly as in the reference.

| Arm | Change from previous row |
|---|---|
| frozen | Replace the primary ridge map everywhere with the two-step map |
| learned | Update the complete student annotation matrix on the prediction objective |
| supervised | Add a 0.1 mean squared error against standardized FIT response coordinates |
| proxy | Recompute proxy similarities and propagate gradients through the selected neighbors |
| clean | Remove teacher control conditioning, initialize process loadings with two gradient steps, train a reconstruction head and remove dictionary-derived loss scaling |

The first four arms keep the original auxiliary control inputs. The last arm tests a bundle of dependency removals. It retains fixed response geometry, the teacher/student schedule, and FIT donor measurements. End-to-end learning here concerns the student path from annotations to predicted gene responses. Discrete graph membership does not carry gradients.

Use the original per-seed TUNE checkpoint rule. Rank the reference and all five arms on three-seed mean TUNE Pearson Δ with the fixed residual reliability rule. Ties favor the reference and then table order. Save hashes, measures of encoder movement and decisions before scoring HOLD. Report all arms and paired changes against the reference using 20,000 bootstrap draws over perturbations after averaging seed scores. Intervals condition on the split and fitted models. This is an exploratory comparison outside VIPER.

## Implementation and replay

The [initialization](step_init.py) uses the FIT rows of the standardized annotation matrix and the 64 measured response targets. It scales the two factors inversely by the square root of 6,766 so the product stays the same. The [student](step_layers.py) learns 433,024 weights. It standardizes the 64 outputs on FIT on each forward pass. The interaction features remain unchanged. The teacher sees the starting coordinates throughout training and updates its own parameters. Both components still use FIT response supervision.

The [training changes](step_patch.py) enter the private copy created by [the launcher](step_fit.py). In the two dynamic graph arms, each masked neighborhood excludes hidden donors and its own query. The model uses the 16 highest remaining cosine similarities at temperature 0.18 for missing gene nodes. Observed values and regulatory regions retain their original inputs. Only the selected scores carry gradients. The other variants keep the initial graph similarities.

The final arm sets the teacher control width to zero. It replaces the process loading solve with two updates from zero, replaces the per-batch variable projection with a trainable 128 × 5,000 reconstruction head, and scales coefficient loss by the reciprocal mean square of FIT response deltas. That last change can alter the relative influence of the losses. The prepared input bundle still contains the historical fits. This experiment replaces their use in the model and keeps the previously constructed response coordinates, cell bags and graph.

Run from the prepared workspace with this directory available as the package `arm`, using the original R1_100 sensitivity library with variable teacher control width. The FIT artifacts, prior, TUNE truth and configuration paths appear in each run specification. Save each model digest next to its checkpoint. On the scoring host provide the previous joint run histories, graph reference scores and FIT noise estimates. The commands below assume fresh output directories.

```bash
set -eu
for arm in frozen learned supervised proxy clean; do
  for seed in 123464 123465 123466; do
    run="step/${arm}_${seed}"
    python -m arm.step_fit work "$run" "$seed" "$arm"
    (cd "$run" && sha256sum model.pt >model.sha)
  done
done
python -m arm.step_score tune
python -m arm.step_score hold
python -m arm.step_neighbors
```

The [scorer](step_score.py) reconstructs a separate library per variant and verifies the patch hashes, teacher and student training flags, input identities, shared minibatch and donor masks over common epochs, earliest TUNE maximum and checkpoint digest. It checks the original TUNE predictions before applying the inference-only residual weights. The weights modify the 0.75 residual branch only. The HOLD command verifies the TUNE lock and bound files before loading targets.

[Gradient norms](step_gradients.json) come from the first minibatch of epoch two, before clipping. Each trainable encoder had a finite nonzero gradient. The same check passed for all six dynamic similarity tensors and all three additional reconstruction heads. [The neighborhood diagnostic](step_neighbors.py) compares the initial and final top 16 candidate lists on TUNE using annotation features only. Donor retrieval also depends on the learned graph and teacher keys, so these lists describe a different quantity from the final retrieval distribution.

## Why did the dynamic graph change so much?

We ran a [feature diagnostic](step_neighbors.json) after checkpoint selection. Of 6,766 annotation columns, 403 are identically zero once centered on FIT. They carry no gradient through a FIT-only linear projection. All 403 had zero weight in every learned and supervised checkpoint. All 403 acquired nonzero weights in every proxy and clean checkpoint.

The dynamic graph is transductive. FIT neighborhoods can include unlabeled TUNE and HOLD nodes. Updating their proxy weights from a FIT objective lets their annotation features influence training. The standard deviation floor also magnifies variation in columns constant on FIT. This path uses annotations and FIT donor values. HOLD outcomes stayed on the scoring host.

For each selected checkpoint, zero the 403 weight rows in a copy of the matrix and recompute the annotation coordinates. The table compares the root mean square change relative to initialization on 82 TUNE rows before and after the diagnostic. Overlap describes the unmodified checkpoint relative to initialization. All entries average three seeds.

| Arm | TUNE RMS | RMS with rows zeroed | Top-16 overlap |
|---|---:|---:|---:|
| Learned | 0.0458 | 0.0458 | 95.33% |
| Supervised | 0.0778 | 0.0778 | 91.90% |
| Proxy | 0.5681 | 0.0325 | 78.23% |
| Clean | 0.5506 | 0.0324 | 77.79% |

This identifies a source of coordinate drift. It does not establish the effect on prediction. No rescoring or reselection used the modified weights. A follow-up can freeze the 403 rows at zero from initialization while retaining every annotation column. Independently, the clean arm changed the coefficient-loss multiplier from 12.6672 to 267.5270, a factor of 21.12. Match the effective scale in a separate contrast to isolate the effect of the auxiliary losses.
