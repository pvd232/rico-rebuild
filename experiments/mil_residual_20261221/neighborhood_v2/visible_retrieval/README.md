# Direct supervision of visible donors

**Keep the current baseline.** Direct retrieval supervision reduced cross-entropy on FIT and TUNE. Its adjusted TUNE correlation rose by 0.000067329, with 41 gains and 41 losses. This one paired seed supports the change in retrieval behavior. It gives weak evidence for a prediction gain.

| Fixed epoch 16, seed 123464 | FIT retrieval loss ↓ | TUNE retrieval loss ↓ | Adjusted TUNE Pearson ↑ | Change vs control |
| --- | ---: | ---: | ---: | ---: |
| Control | 7.484946 | 7.266654 | 0.668987964 | — |
| Previous graph embedding supervision | 7.480673 | 7.269909 | 0.668977466 | −0.000010498 |
| Visible-donor supervision | 7.412780 | 7.207440 | 0.669055293 | +0.000067329 |

The paired standard error across 82 TUNE queries was 0.000170. The mean absolute change per query was 0.000864. The improvement is smaller than the variation across queries. It also changed sign over training. The decision uses the fixed endpoint in the [plan](PLAN.md).

## What changed

The loss reached all three retrieval parameters on every scheduled update. The response and retrieval gradients in that block had a negative cosine on 179 of 180 updates, with a mean of −0.704. The continuous rule reduced the head coefficient 97 times. The mean auxiliary gradient norm relative to the response reference was 15.93% in the head, 4.90% in the annotation projection and 8.00% and 7.89% in the two graph layers. The first 44 base updates matched the control. All 180 scheduled updates delivered supervision. Hidden donors received zero probability.

The mean total variation between the control and treated donor distributions was 1.56%. The models shared 1,285 of 1,312 top-16 donor selections. The number of top-16 selections among each query’s 96 phenotype neighbors went from 825 to 830. The probability fit improved while donor rankings changed little. The experiment cannot identify whether the remaining limitation comes from the target, the optimizer or the response readout.

The [separate all-nonself run](https://github.com/pvd232/rico-rebuild/blob/da0c08192d05a873c2c5ec5ef2b35cf052d8b88c/experiments/gnn_neighborhood_verified/retrieval/RESULTS.md) scored 0.669173237, a gain of 0.000185273. I compared its saved control TUNE predictions with this control and found exact array equality. It used the same seed, included hidden keys in the auxiliary distribution and logged conflicts without this attenuation rule. That run is outside this certificate and cannot isolate the effect of donor eligibility.

## Decision

Keep the gradient budget fixed. If direct supervision advances, replicate the same visible-donor comparison at the two remaining paired seeds before changing the training recipe. Record both retrieval loss and response correlation. A consistent drop in retrieval loss with flat response correlation would be evidence against using this target as the primary route to a better predictor. Reserve fresh validation data for confirmation because these TUNE queries have informed prior development.

## What the checks establish

VIPER run `01MAE3DBSPYJGFE3NX36VBTRFA` verified 36 metric records. The [export checker](check.py) reproduced the paired difference from 82 query witnesses per model and checked its parent references. The [full report](full/report.json) contains the exact rational values.

The [training plan](PLAN.md) fixed seed 123464 and epoch 16 before any results. In the [records](full/report.json), U is the original control, P is the [previous continuous C](../CONTINUOUS.md), and C is this visible-donor run. The worker reuses the C directory with `V2_BUDGET=visible`. The graphs and forward model are unchanged. The supervision now differentiates through the query, the biological priors, the common projection and the temperature. Teacher response keys stay detached. The extra head block covers three trainable parameters. The 25% limit, reference floor and ramp are unchanged. The scalar offer can change because it depends on the gradients of all participating blocks.

The [loss](../placement/visible.py) uses the production donor score before residual reliability adjustment. It masks every hidden donor including the query. For each training query it restricts the same FIT top-96 distribution to eligible donors and renormalizes. The head conflict counts compare the auxiliary gradient with the coefficient and gene-correlation reference gradient. They describe pre-clip gradients. The effect of an AdamW step on validation performance remains an empirical question.

The [checkpoint probe](../placement/probe.py) recomputes the visible retrieval loss on the 14 realized epoch-16 FIT masks using the fixed final weights of each model. Each row and mask digest must match its training trace. FIT is in-sample. The TUNE diagnostic constructs a top-96 target from each TUNE response against the fixed FIT responses in float64, using cosine similarity and temperature 0.2. It compares this target against each model’s production probabilities over all 1,703 FIT donors. The FIT and TUNE losses have different candidate sets. Compare models within each column. The TUNE targets enter only the offline comparison.

The [VIPER assessment](confirm/assessment.py) binds the worker manifest, source hashes, checkpoint receipts, selected epoch, prediction arrays and trace data to the run. It verifies optimizer counters and teacher streams. [Lean](lean/Trace.lean) checks paired rows and masks, warm-up records, hidden probability, coverage of all three head parameters and conflict counts. The [coefficient proofs](full/Coefficients.lean) check maximal feasible binary32 weights for the recorded gradient summaries. [Donor.lean](lean/Donor.lean) checks each reported top-16 set against the probability bits, computes overlaps against supplied target IDs and checks mean total variation to 12 decimal places. [Pearson.lean](lean/Pearson.lean) brackets each Pearson score within 10⁻¹². The [metric records](full/measurements.jsonl) certify rational arithmetic on the supplied witnesses. The paired difference cites both score parents.

The audit trusts the data and model execution, tensor capture, conversion to numeric witnesses, target construction and floating-point logarithms. It does not prove the CUDA training computation or future generalization. The query-level standard error is descriptive. It assumes independent queries and excludes variation across training seeds. HOLD outcomes remain sealed.

## Reproduction

Run `python3 check.py` in this directory to check the published exports against their receipts. The [model archive](full/visible-object.json) identifies the private checkpoint generation. [Worker file hashes](full/worker.sha) correspond to training commit [22775c38](https://github.com/pvd232/rico-rebuild/commit/22775c38676961fc88e0d76cca2ace92f4ef5b61). Use the controller in this directory in place of the parent controller and stage `donors.sh` beside it. After training, use the same corrected work and arm code for U, run [prior.sh](prior.sh) to restore P, then run [donors.sh](donors.sh) and [probe.sh](probe.sh) with arguments `U P C` for the latter. The probe module was added after the training files were pinned.

To replay the audit from the original observations, follow the [full audit instructions](../continuous_audit/README.md#replay-either-viper-audit) with `phase=full` and replace the directory name `continuous_audit` with `visible_retrieval`. The [receipt](full/receipt.json) gives the private evidence archive digest and generation.
