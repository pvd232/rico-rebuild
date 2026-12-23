# Process graph decision · 23 December 2026

Keep G unchanged. Functional and Machinery remain diagnostic. Test the two-field readout again before adoption. HOLD is shown for inspection only. The inclusion rule in decision.txt applies to the two replicated source families and uses TUNE exclusively.

## Paired source tests

Mean Pearson correlation across 82 TUNE or 272 HOLD perturbations, each with 5,000 genes. Each cell shows TUNE / HOLD. Fixed epoch 16, 224 updates, matched draws within seed.

| Seed | G | Functional | Machinery |
|---|---|---|---|
| 123464 | 0.671204 / 0.632321 | 0.671508 / 0.631557 | 0.671889 / 0.631896 |
| 123465 | 0.677545 / 0.633875 | 0.677619 / 0.633418 | 0.677519 / 0.633798 |
| 123466 | 0.673092 / 0.633602 | 0.673363 / 0.632835 | 0.673504 / 0.633150 |
| Mean | 0.673947 / 0.633266 | 0.674163 / 0.632603 | 0.674304 / 0.632948 |

Functional won three seeds and 46/82 perturbations after averaging seeds. Mean paired TUNE gain +0.000217, 95% interval [−0.001032, +0.001461]. Machinery won two seeds and 41/82 perturbations. Mean +0.000357, interval [−0.000066, +0.000811]. Both miss the requirement that the lower bound exceed zero. The intervals resample perturbations 20,000 times after seed averaging. They do not quantify uncertainty over new seeds or cell lines.

Machinery touched 12 TUNE perturbations directly. Their mean gain was +0.001441, positive on all three seeds, with 9/12 positive on average. The other 70 gained +0.000172. Removing the five largest gains across all 82 leaves −0.000006. This deletion is a sensitivity check. No observations were removed from scoring.

## Readout diagnostics

Seed 123464. All deltas use the original G on that seed. The heterograph configuration was held fixed. Training could change the learned weights.

| Arm | TUNE | Δ TUNE | HOLD |
|---|---:|---:|---:|
| G | 0.671204 | +0.000000 | 0.632321 |
| Functional | 0.671508 | +0.000305 | 0.631557 |
| Machinery | 0.671889 | +0.000686 | 0.631896 |
| RNA | 0.671499 | +0.000295 | 0.631978 |
| Full | 0.671301 | +0.000097 | 0.631685 |
| P1 · G rank 64 | 0.671161 | -0.000042 | 0.631656 |
| P2 · Full rank 64 | 0.671610 | +0.000406 | 0.631211 |
| P3 · block normalization | 0.671068 | -0.000136 | 0.631585 |
| P4 · learned weights | 0.671051 | -0.000153 | 0.631481 |
| P5 · two fields | 0.672124 | +0.000921 | 0.631955 |
| P6 · four fields | 0.672180 | +0.000977 | 0.632160 |

P1 expands the original graph projection to rank 64. P2 applies rank 64 to Full. P3 normalizes each of four blocks before concatenation and global normalization. P4 adds four learned global multipliers. They finished at 1.116, 1.209, 0.838 and 0.837 in original, Functional, Machinery and RNA order. P5 normalizes the original and combined expansion independently, with separate rank-32 gene fields. Its decoder gains moved from equal shares to 0.552 and 0.448. These parameters alone do not measure causal contribution.

P6 has four separate rank-32 fields. The equal, 70/10/10/10 and 94/2/2/2 starts failed the FIT calibration requirement before training. The 48/48/2/2 split passed. Each completed architecture targeted a 5% relative RMS change on the same 128 FIT monitor examples under the same shared gain budget. This makes P6 a test of that initialization and architecture together.

P6 finished with signed gains +0.269, +0.251, +0.242 and −0.237. The sign of a learned field is relative to its learned basis and cannot establish biological inhibition. P6 won 45/82 against G. Its mean gain fell to −0.000124 after removing its five biggest gains. The 10,000-draw paired 95% interval versus G was [−0.000292, +0.002355]. P6 minus P5 was +0.000056 on TUNE. The relative starting gains and latent capacity both changed, so this comparison cannot isolate field count.

P5 won 49/82 versus G. Perturbations with over half the initial squared process norm from the expanded block gained +0.002917 on average (24 queries), the rest +0.000095 (58). Yet P5 won only 38/82 versus Full (+0.000823) and 32/82 versus P2 (+0.000514). Removing its five largest gains over G leaves +0.000057. The 95% paired interval for P5 versus G includes zero. Treat all readout contrasts and subgroup results as exploratory. There was no multiple-testing correction.

## Biology and implementation

The original compiler assigns roles in Reactome reactions, CORUM complexes and mitochondrial pathways. It groups 3,789 supported nodes into 2,980 groups and pools the remaining 10,495 into a single fallback. Offline support uses two hops. The live encoder has zero propagation depth. It sums weighted direct exposures, applies tanh, averages within each group and normalizes the pooled vector. The learned projection maps 2,981 coordinates to 32 coefficients. Multiplication by a learned transformation of the fixed response basis produces a bounded scalar per gene. The shared decoder combines these values with donor-derived features. This is an estimate of perturbation exposure. No biochemical activity was measured.

Full adds 1,422 Functional groups, 25 Machinery groups and 72 RNA groups. The median added share of squared input norm was 24.68%. Centered FIT effective rank rose from 201 to 315. The first 32 principal components account for 45.3% and 39.6% of variance respectively. Learned predictive directions may have different variance. P2 versus Full gained +0.000309 and P1 versus G lost 0.000042. This leaves the rank hypothesis open.

For 76 common queries, the mean measured response correlation among up to 16 positive-cosine FIT neighbors was 0.3532 in G, 0.3421 with Functional, 0.3536 with Machinery, 0.3186 with RNA and 0.3302 with Full. All FIT pairs averaged 0.1002 on those queries. Fractional weights handle ties. This checks the initial process representation separately from the learned donor selection. RNA reduced neighbor agreement by 0.0346 (paired 95% interval −0.0576 to −0.0157).

Keep reaction roles, complex and subcomplex identities, and distinguish missing support from evidence of a common function. [Replogle et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9380471/) found high expression similarity within complexes and distinct Integrator module phenotypes in this same research lineage. [EpiFactors](https://pmc.ncbi.nlm.nih.gov/articles/PMC9825597/) provides curated complex membership. Only 24 EpiFactors and one Complex Portal group survived here. [GO-CAM](https://geneontology.org/docs/gocam-overview/) links activities causally. Only nine GO-CAM nodes survived along with 1,415 GOA nodes before grouping. The current compiler collapses activity relations into labels and endpoint roles. This comparison cannot evaluate directed propagation. [Van Nostrand et al.](https://www.nature.com/articles/s41586-020-2077-3) measured binding and knockdown effects separately. Treat RNA binding as distinct from evidence of a signed expression effect.

## Provenance

Base revision c2cdf7cb808367a0159aa5887825f69e42d0c392. Fast L4 training and checkpoint replays used the worker trainer. VIPER ran and verified the paired TUNE, neighbor and contrast diagnostics. HOLD was scored locally against the historical targets after matching IDs and checking the reference hash. The seed 123464 G replay allowed 3e−6 absolute tolerance on an intermediate cross-device check after two entries exceeded 1e−6. The final prediction comparison retained atol 1e−6 and rtol 1e−5. G's saved epoch-16 TUNE predictions remained the decision reference.

See results.json for scores, per-query TUNE differences, hashes and run IDs, geometry.json for response neighborhood results and contrasts.json for the paired sensitivity checks. Individual worker comparisons use 10,000 bootstrap draws. The combined contrast diagnostic uses 20,000. The result files contain no HOLD targets. Worker dependencies and private inputs remain external to this checkout.
