# Experiment: RICO representation transfer and the value of individual cells

## Question and hypothesis

Does a frozen graph-conditioned query transfer to simple readouts? Does variation within a perturbation improve prediction through teacher training, through the donor key at inference, or neither? At a fixed cell budget, how should depth trade against coverage?

Hypothesis: The graph improves generalization beyond a matched zero-injection representation. Cell variation helps a newly trained teacher even if a mean suffices at inference. Both effects may be small or negative.
Falsification: A paired interval entirely below zero contradicts the corresponding positive hypothesis. An interval spanning zero is inconclusive. Equivalence requires the entire interval inside ±0.001 Pearson. Treat these as exploratory criteria on K562.
Author: RICO research team

## Inputs and provenance

Run ID: <producing run ID from resolved.yaml>

This is a prospective journal template. Preserve it at its reviewed Git revision. Only a verified VIPER run may fill the slot. Record independent pilot receipts separately. The [earlier exploratory results](../../docs/publish/transfer.md) motivated this design and do not count as new replications.

Use db008ed097974d3aad15a7ccab69414713db2c25 as the source baseline. K562 Essential uses 1,703 FIT, 82 TUNE and 272 HOLD perturbations and 5,000 ordered genes. Match the [G checkpoint digests](../gnn_neighborhood_verified/replication/lock.json), archived H initial map, corrected STRING features, prior axes and prepared FIT observations from the transfer study. Log content hashes, split order, seeds, software, predictions, failures and parent artifacts. Verify counts, labels, units, finite outputs and unique IDs before scoring. Keep cell-level data private.

## Comparison and methods

### Stage 1. Launch a CPU pilot on K562 after unanimous review

These are independent numerical pilots on the available Mac CPU. Use two threads per job, at most two jobs and no new cloud resources for this stage. Stop a job on a failed invariant. Preserve partial records and retry only failed units after diagnosis. This stage tests feasibility and scientific signals. It does not certify downstream stages.

**Readout transfer.** Compare raw supported standardized annotations, their FIT SVD256 projection, matched ridge Family64, frozen G query and the same G student with graph injection bypassed. Cross G parents 123464–123466 with both probes. Use the same ordered FIT matched residual matrix for all readouts. Center and standardize each representation on FIT with a 1e−6 scale floor and zero unsupported columns. Fit kernel ridge with a training intercept and penalty 1 after dividing the linear Gram matrix by its mean training diagonal. Also average the 32 nearest FIT responses by cosine with uniform weights and stable FIT-order ties. No parameter selection. Report G minus bypass for each readout and G minus ridge as a secondary comparison. These are supervised transfer probes. A graph trained with FIT outcomes and proxy donors has different information from annotation-only methods. A retrained graph-free control and a FIT-neighbor baseline using the same response memory are required before attributing gains to topology.

**MIL teacher pilot.** Use the saved projected FIT pool (239,844 × 64), the G 123465 teacher architecture, FIT identity covariates and response targets. Initialize fresh teacher weights. Sample up to 32 real cells per perturbation without replacement once per seed (1223, 1224, 1225), sharing indices across arms. Compare original sampled bags with exact repeated sampled means at identical lengths. Keep target means and all upstream transforms fixed. Train for five epochs per arm, 128 perturbations per batch, paired order and initialization, AdamW learning rate 0.001, weight decay 0.01, clip 5, original six teacher loss terms and self-excluded FIT bank refreshed each epoch. No early stopping. Record losses and key dispersion.

Fit a separate diagnostic student for each teacher by ridge regression from matched Family64 to its training-condition FIT keys, using the same kernel scaling and penalty as above. Normalize predicted and measured keys, then retrieve the common FIT matched responses by cosine softmax at 0.1. Freeze the student and cross training bags (original or mean) with donor-key bags (original or mean). Evaluation perturbations supply identity only. This tests teacher learning with a simple student. It cannot replace a full MIL refit.

Primary teacher contrast is original training minus mean training, both evaluated with mean bags. Also report the training effect at original bags, the inference effect in each training arm and their interaction. A positive training effect with negligible inference dependence supports a training role. Differences could also reflect optimization or fixed upstream supervision. Report the paired differences regardless of sign.

### Stage 2. Full MIL mechanism study

Refit both teacher and native MIL student from initialization for original and repeated-mean conditions with full eligible bags. Cross both evaluation conditions as above. Pair seeds 123464–123466. Use the same recipe as G, including 25 initial teacher epochs, 16 student epochs and 224 student updates. Hold projection, response labels, prior evidence, matched donor bank, supervision, draws and inference policy fixed. Keep equal bag membership even through farthest-cell sampling by selecting indices before replacement. Compute means on the selected rows. Track the raw and reliability-adjusted readouts separately. Use adjusted as primary. Compare raw and adjusted changes to detect compensation by the fixed reliability path.

Then refit under the following interventions. Apply them inside each selected bag in the projected space. Verify sample means, retained moments and unchanged membership in float64 to relative and absolute tolerance 1e−6 before casting. Keep singleton bags constant. Use paired randomized replicates with seeds 1223–1225.

| Input | Construction | Question |
|---|---|---|
| Gaussian marginals | Center independent standard normal draws and rescale each column to its observed sample SD, keeping constant columns fixed, then add the observed mean | Do marginal second moments suffice? Finite samples retain chance correlations. |
| Marginal shuffle | Independently permute rows in each coordinate | Do joint dependencies help? |
| Covariance preserved | Apply a random orthogonal rotation in the cell subspace orthogonal to the constant vector, then restore means | Is there information beyond sample covariance? Check artificial support and outliers. |
| Summary teacher | Predict keys from mean, diagonal variance and count with a parameter-matched MLP | Can explicit uncertainty summaries replace attention? |
| Pooling | Uniform final pooling, and separately disable self-attention | Does cell selection or contextualization matter? |

Compare each with original and mean-only training. Measure split-half reproducibility, variance, covariance effective rank, key cosine, coefficient errors, attention entropy, effective cells, donor concentration and prediction correlation. Define response fraction as the fraction beyond a prespecified control-derived 95th percentile of projected distance to the control centroid within GEM. Fit thresholds on separate controls. Stratify by FIT bag properties for donor diagnostics. For held-out gene analyses use evaluation-only strata after prediction lock. Treat attention associations with depth, state and GEM as diagnostics.

### Stage 3. Technical controls and true training budgets

Adopt the [GEM protocol](../../docs/publish/README.md) and [efficiency protocol](../../docs/publish/efficiency.md) at the source baseline. Reconcile raw barcode and QC identities first. Cross original, repeated mean and mean-plus-variance training with pooled, same-GEM, unrestricted OT and within-GEM OT. Include OT lane-mass preservation, disjoint scoring controls, lane-preserving shuffles and control-only nulls. Report the original-minus-mean contrast within each anchor and its change after lane matching. Use the same evaluation targets across arms.

Rebuild all response-dependent transforms from retained cells before measuring training efficiency. Vary per-gene depth and FIT breadth separately for MIL, and FIT breadth for Hopfield. Use the exact equal-budget grid 425 × 64, 850 × 32 and 1,700 × 16 (27,200 cells each). This supersedes the approximate grid in the budget note. Report caps and actual counts. Where shortfalls occur, use nested gene lists and redistribute unused slots among retained genes with spare cells by seeded round robin, reporting resulting depth distributions. If a common total is infeasible, reduce all arms to the largest common achievable total and label it. Include a separate unredistributed capped analysis. Match optimizer updates, paired cell draws, and control budgets. Condition no claim about acquisition cost on a full-data checkpoint.

Replicate on RPE1, Jurkat, HepG2 and K562 GWPS with separate within-screen fits. Check the broader candidate inventory for metadata access, single-gene knockdown, control support and duplicate screens. Lock screen-specific splits before training. Use K562 GWPS as a separate screen in summaries. Keep unseen-line transfer separate and exclude target genes across source screens for a novel-gene claim.

## Evaluation and release

Use mean per-perturbation Pearson across 5,000 genes for K562. On new lines lock a within-screen gene panel. Stage 1 uses the same common targets as the transfer study. Lock predictions and their hashes before scoring HOLD. Report TUNE and HOLD for every completed arm. Average paired effects across seeds within gene, then bootstrap genes 20,000 times with seed 1221 for descriptive 95% intervals. Report median, win count and sensitivity to removing five largest gains. Seed dispersion is separate. For confirmatory claims on new lines preregister the three primary contrasts (two readouts and teacher training), use Holm correction within that family at 0.05 and treat all other mechanism tests as exploratory. Use the simultaneous efficiency rule in the linked budget protocol.

Stage 1 may launch as soon as the same plan has unanimous review. Before later jobs require a validated native runner, artifact parents, resource estimate, matched input manifests and a successful small replay for that exact recipe. No score-based gate. Preserve the prelaunch record and add dated results with run identities and deviations. Do not describe direct CPU pilots as verified VIPER runs.

## Observations

Pending prospective execution. Earlier observations remain in the linked transfer report.
