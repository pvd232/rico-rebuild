# RICO | Which control cells improve prediction?

[Future plans: distribution-aware teachers and generative distillation](FUTURE_PLANS.md)

Five-page ML Genomics study. Draft protocol based on [c2cdf7cb](https://github.com/pvd232/rico-rebuild/tree/c2cdf7cb808367a0159aa5887825f69e42d0c392). [Component trace](components.md) · [Run matrix](runs.csv) · [Raw GEM counts](gem.csv)

**Primary question.** Does state matching improve prediction of unseen genetic perturbations after accounting for the capture lane? The first comparison is within a fixed cell line and screen. Test whether the conclusion replicates across lines. Reserve claims about transfer to unseen cell types for a separate evaluation.

## A reason to test GEM first

[Replogle et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9380471/) describe processing in GEM groups and sequencing-depth differences. [TxPert](https://doi.org/10.1038/s41587-026-03113-4) motivates batch-matched differences. [Nadig et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11244993/) aggregate controls and treated cells within GEM across these five screens. Lane can capture handling, time and cell composition as well as technical noise.

I read the raw H5AD observation metadata for all five screens. Each observed group had non-targeting cells before QC. A control cell's lane predicted its sequencing depth even when that cell was excluded from the lane average.

| Screen and raw source | Cells | GEMs | Controls | Per GEM | Depth error reduction | Shuffled 95th percentile |
|---|---:|---:|---:|---:|---:|---:|
| [K562 Essential](https://ndownloader.figshare.com/files/35773219) | 310,385 | 48 | 10,691 | 116–281 | 17.03% | −0.27% |
| [RPE1](https://ndownloader.figshare.com/files/35775606) | 247,914 | 56 | 11,485 | 119–260 | 36.35% | −0.33% |
| [Jurkat](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/GSE264667_jurkat_raw_singlecell_01.h5ad) | 262,956 | 55 | 12,013 | 39–290 | 36.81% | −0.31% |
| [HepG2](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/GSE264667_hepg2_raw_singlecell_01.h5ad) | 145,473 | 56 | 4,976 | 5–123 | 42.78% | −0.69% |
| [K562 GWPS](https://ndownloader.figshare.com/files/35775507) | 1,989,578 | 267 | 75,328 | 27–387 | 54.41% | −0.31% |

Reproduce per file from obs/gene decoded with obs/__categories/gene equal to non-targeting, integer obs/gem_group and log1p(obs/UMI_count) in source order. Divide the sum of squared leave-one-out errors using the same-GEM mean by that using the screen mean, then subtract the ratio from one. Shuffle GEM assignments among controls 199 times with NumPy default_rng(1223) reset per file. Report the 0.95 quantile of the same statistic. Two metadata reads agreed on totals, group counts and control ranges. These numbers measure raw depth predictability. Normalization may remove this association. The remaining effect on expression and predictive accuracy is open.

## K562 Essential after expression normalization

The full raw file matched the [pinned SHA-256](../../src/rico/plans/atlas_foundation.py). All 310,385 cell barcodes were unique. On the CPU, I used all 10,691 raw non-targeting controls and 8,563 genes. I divided each float32 count row by its library total, multiplied by 10,000 and applied log1p. I then predicted each control vector from the remaining controls. For each group of size n the leave-one-out residual equals n/(n−1) times the deviation from its full group mean. I summed squared errors across genes and averaged across cells in float64.

| Reference | Mean squared Euclidean error per cell | Reduction vs pooled |
|---|---:|---:|
| All other controls | 1009.4081 | — |
| Other controls from the same GEM | 1005.2760 | +0.4094% |
| Other controls from a shuffled GEM | 1013.8694 | −0.4420% |

The shuffled check used one size-preserving permutation in source order with NumPy default_rng(1223). The control-count-weighted average of the 48 group means reproduced the pooled mean. The worker has the raw barcode/GEM/control mapping and raw-cohort normalized means under `~/gem`. Recompute means after applying the final control mask.

GEM carries a small amount of predictive information about normalized expression. Raw depth and expression use different endpoints. Neither percentage estimates how much of the perturbation-level Pearson gain comes from matching. Shared reference noise can favor the matched arm, so repeat scoring with disjoint, lane-stratified halves of the control pool, swap halves and average the paired contrasts.

## Five training references

Use exactly the same treated rows, eligible controls, features, splits and transformations in each paired run. For treated cell i subtract one of the following anchors. Average the resulting cell differences within perturbation, giving each treated cell equal weight. Preserve the individual differences for MIL. Let μ_b be the mean of eligible controls in GEM b.

| ID | Anchor | Paired question |
|---|---|---|
| P | Screen-wide control mean | Common reference |
| B | μ for the treated cell's GEM | B − P measures capture matching alone |
| O | Existing unrestricted unbalanced OT, row-normalized | O − P measures the original gain |
| W | Refit identical OT separately in each perturbation × GEM using only controls from that GEM | **W − B** measures state weighting conditional on GEM |
| M | For each treated cell, sum μ_b weighted by O's total weight in each GEM | **O − M** measures within-GEM weighting under the exact original OT lane mixture |

B weights GEMs by the treated population of each perturbation. W retains the global whitening transform, cost scale, epsilon and relaxation. Normalize the input masses in each block. W changes feasible support and sample size. M avoids that ambiguity. With O weights wᵢⱼ, M replaces wᵢⱼ by the sum over j's lane divided by its control count. Verify that the lane masses are identical to O to numerical tolerance. O − P equals (M − P) + (O − M) for paired scores on one fixed target. This arithmetic partition does not identify a causal mediation effect.

**Checks before fitting**

1. The [slim atlas defaults](../../src/rico/config.py) omit gem_group. Join raw screen × cell_barcode to the exact rebuilt masks, verify uniqueness, coverage and row order, and hash the join. Keep every screen separate. Confirm the rebuilt K562 control identity list (10,462), since the October reference used 10,576. Do not reconstruct a mask by count.
2. Freeze donor and scoring control IDs. If any GEM lacks controls, exclude its treated rows in every matched comparison and report losses by perturbation. Repeat with at least 20 controls per GEM as a sensitivity analysis. Report effective controls 1/Σw², same-lane mass and cross-lane mass by arm. Flag HepG2 first.
3. Check W has no cross-lane mass, row sums equal one, global and matched differences reconstruct the same treated mean, and single-lane fixtures give P=B and O=W. Check shuffled GEM labels preserving sizes. Split non-targeting cells within lane into pseudo-treated and disjoint donors. Compare null mean-shift norms after CP10K/log1p and held-out lane predictability. A lower null residual might also reflect loss of real state variation. Check preservation of perturbation profiles across independent GEM halves.
4. Save ordered per-cell anchor indices or sufficient statistics, perturbation means, convergence diagnostics and hashes. Refit every dependent FIT transform and predictor per arm. Keep unrelated priors and the control-only program bank fixed. Avoid changing conditioning, correction and centering in the same contrast.

## Scoring and advance decisions

Use K562 Essential for development. Keep its 1,703 FIT / 82 TUNE / 272 HOLD split. For new screens freeze target-gene grouped splits before model fitting, including all guides for one gene together. Publish membership, mapping losses, seeds and expression axes. Match the K562 gene assignment where possible. Use controls and FIT for feature selection. Fit each line separately. For comparisons across screens report shared targets as a sensitivity analysis. Exclude a held-out gene from every training screen if pooling. Reuse of K562 HOLD during development precludes a fresh test claim.

- Primary endpoint on new screens is mean perturbation Pearson Δ across a fixed within-screen gene panel against the same B target for every prediction. Independently rescore every prediction against the common P target for historical comparison. Report both TUNE and HOLD, with the prediction digest locked before HOLD. Keep treatment response values out of inference. State explicitly which response space each model returns. Do not add an oracle control offset.
- Pair randomness, minibatches, hidden donors, updates and selection policy. Average within-gene score differences across seeds, then bootstrap genes 20,000 times (seed 1221). Report the mean, 95% interval, median, win fraction and sensitivity to the five largest gains. For the four-line summary average lines equally, with K562 Essential representing K562. Resample shared gene identities together. Show each screen separately. The intervals condition on these fits and lines.
- If B reproduces O's gain and W − B and O − M are near zero with narrow intervals, the data favor a lane explanation. Before external scoring use ±0.001 Pearson as a proposed practical equivalence margin. Require intervals wholly inside it for equivalence. Positive W − B and O − M on independent screens support additional within-lane information. If only O wins, inspect cross-lane support and target dependence. Wide intervals leave the question open.
- Compare every screen to a FIT mean, annotation ridge and fixed cosine donor average. Reproduce TxPert where inputs and splits permit, using a common scorer. Never import a literature score as a matched baseline.

## Breadth and paper layout

Start with the four essential screens above. K562 GWPS adds breadth within K562 and target overlap with Essential. Use a separate split and no cross-screen donor leakage. The [TxPert repository](https://github.com/valence-labs/TxPert) identifies the same four lines. Expand to every accessible human single-gene CRISPRi transcriptome screen with controls, target labels, adequate FIT support and documented capture metadata for GEM claims. Search sources by experiment and accession and deduplicate derivative caches. Track exclusions.

| Next source | Contexts to check | Admission decision still needed |
|---|---|---|
| [X-Atlas/Pisces](https://xaira-therapeutics.github.io/X-Cell/) | HCT116, HEK293T, HepG2, iPSC, resting and activated Jurkat, differentiating iPSC | Check access to training cells, controls, lane IDs and target overlap. Report states separately. |
| [Arc 2025](https://arcinstitute.org/news/virtual-cell-challenge-2026) and [2026](https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up) | H1, Cal-33, HeLa, Jurkat, AC16, MOLM13, U-87MG | Check available labels, matching fields and terms. Keep the zero-shot challenge separate from within-line training. |
| [Illumina](https://www.illumina.com/areas-of-interest/genomics-in-drug-development/cell-atlas.html) | Access-dependent contexts | Inventory only if available. Keep activation, drug screens and combinations outside the knockdown table. |

Budget 0.6 page for question and precedent, 1.2 for methods and one shared diagram, 0.7 for data and evaluation, 1.1 for the GEM figure, 0.8 for the component table and limitations, 0.6 for references. Put the full screen ledger, seeds, run receipts and secondary checks in Git. If space tightens, retain the GEM figure and shrink architecture history.
