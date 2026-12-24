# Can the process graph improve donor retrieval?

The [16-epoch comparison](WIDE.md) suggested that auxiliary supervision can improve a representation even after restoring the original proxy similarities. This follow-up probes whether process membership supplies additional information. All three mask256 checkpoints stay frozen. No training or model selection took place here. The diagnostic informed the next intervention on the same splits, so these results are exploratory.

## Current architecture

The student receives an annotation projection and interaction features. Its regulatory graph uses up to 16 eligible FIT donors to impute missing gene signals. The process route separately pools signed seeds into 2,981 normalized group activities, then maps them into 32 factors for decoding expression. At depth zero, the program uses direct memberships. Earlier [depth diagnostics](../../docs/results/direct_mil_gap/regulatory_priors/process_depth_trace_v1/RESULTS.md) found little transmission beyond the first steps. Earlier [TxPert operator tests](../../docs/results/direct_mil_gap/IDENTITY_MIGRATION_RESULTS.md) used a different split and model. Their scores are not comparable here.

Both probes below use the initial role weights and normalized activities before fitting the process-to-expression projection. No decoder coefficients or supervised process weights enter the similarities. Of 1,703 FIT, 82 TUNE and 272 HOLD perturbations, respectively 1,404, 77 and 243 have nonzero activities.

## Simple donor diagnostic

[process_probe.py](process_probe.py) uses each mask256 checkpoint's annotation projection, FIT normalization, cosine similarity and temperature 0.18. It predicts benchmark expression directly from 16 weighted FIT profiles. These scores describe the diagnostic alone.

| Prior used for retrieval | TUNE | HOLD |
|---|---:|---:|
| Annotation cosine | 0.573349 | 0.547368 |
| Add process cosine before top-16 selection | 0.574121 | 0.541118 |
| Same addition with covered FIT process rows permuted | 0.460360 | 0.457365 |
| Keep annotation donors, add process cosine before temperature scaling | 0.573395 | 0.530513 |
| Keep annotation donors, add process cosine after temperature scaling | 0.580575 | 0.549025 |

The equal-weight sum retained 72.88% of the original HOLD donor slots. The fixed-membership runs followed this initial screen. Adding process cosine before temperature scaling amplifies it by 1/0.18. Adding it afterward limits its magnitude to one logit. The smaller correction improved average HOLD by 0.001657, with paired interval −0.001314 to +0.004760.

## Frozen full-model intervention

[process_replay.py](process_replay.py) runs in the generated wide scoring package with the mask256 library first on the import path. The saved TUNE predictions and the prior per-perturbation scores reproduced before intervention. The change applies only to missing gene imputation inside the regulatory graph. It preserves eligible indices, hidden-donor exclusions, observed values, final retrieval, the trained process decoder and all weights. Unmapped nodes receive zero extra logits.

For gene g and selected FIT donor j, the new softmax logit is annotationCosine(g,j) / 0.18 + processCosine(g,j). This changes weights after selecting donors. The final MIL retrieval has its own learned operation.

| Split | Original | Adjusted | Change | Positive changes | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| TUNE | 0.665841 | 0.666528 | +0.000687 | 50/82 | +0.000070 to +0.001455 |
| HOLD | 0.626227 | 0.626358 | +0.000131 | 137/272 | −0.000139 to +0.000448 |

HOLD changes were +0.000169, +0.000161 and +0.000064 in seed order 123464–123466. Intervals resample perturbations 20,000 times with seed 1221 after averaging paired differences across seeds. HOLD uncertainty includes zero. This is a small effect on existing checkpoints.

[Scores and replay receipts](archives/process_probe.zip) include the simple diagnostic and per-perturbation arrays for full MIL. Compare bounded_SEED to mask256_SEED within each split. Archive SHA-256 is fcbffb7c1a946e00dd69c84efb7e933eadd0960d440d59e7abbdfce57e736e43.

## Proposed shared encoder experiment

1. Hold the main graph's SVD256 donor list and similarities fixed throughout training. Train the annotation encoder through the direct student path and a separate masked FIT donor objective with live similarities. This isolates the earlier supervision hypothesis.
2. Keep that architecture and add a process head to the same encoder. Predict the normalized direct process activities from the shared representation for covered FIT genes. Use a separate projected head and cosine loss. Exclude uncovered rows from this objective. Keep the process decoder intact and exclude response-fitted process coefficients from the target.
3. Repeat with the same process targets permuted among covered FIT genes. This distinguishes biological correspondence from the regularization provided by a second objective.
4. Cross each checkpoint with the fixed, one-logit process correction at inference only. This separates the effect of shared training from donor reweighting. Use the same three seeds and report both splits. No training outcomes for this design are claimed here.
