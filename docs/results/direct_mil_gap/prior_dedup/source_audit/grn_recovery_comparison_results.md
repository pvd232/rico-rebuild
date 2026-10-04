# GRN recovery: first mechanical-repair comparison

## Completed execution

GitHub Actions run **36109862564**, job **107990633359**, completed successfully at commit **1711d695b84430ebe933edbfb4b6a4d70c80bb51** on the self-hosted L4. Five configurations and three paired seeds completed training, TUNE selection, frozen HOLD prediction, HOLD scoring, independent reconstruction, and Viper Cloud publication. The experiment implements the first comparison in `experiments/grn_recovery/execution_plan.v1.yaml`, not the later curated-versus-raw-Joung-signature comparison.

The operator is repaired, but this fixed-recipe feature replacement does not establish a predictive gain. Original canonical HOLD PD reproduces **0.5707383155822754** exactly. Repaired physical PPI plus Joung scores **0.5705925226211548** canonical HOLD, and **0.570507287979126** three-seed mean versus **0.5706992745399475** for the original. The paired score-vector mean change is approximately **-0.000192032**; its conditional 95% paired-perturbation bootstrap interval is **[-0.001101484, +0.000857442]**. TUNE selects the original arm. No model was promoted and no accepted model or source artifact was overwritten.

## All prespecified results

Canonical is seed 123457. Means are averages of individually scored models, not ensemble scores. The other seeds are 123458 and 123459. Every checkpoint and inference policy is selected on the existing deployment-routed TUNE grid. The benchmark is the repeatedly used developmental HOLD, not an untouched final test.

| Configuration | Canonical TUNE | Mean TUNE | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|---:|
| Historical accepted feature | 0.334134370 | 0.333681464 | 0.570738316 | 0.570699275 |
| Restart only | 0.334108353 | 0.333664815 | 0.570592284 | 0.570563912 |
| Repaired physical PPI only | 0.333918333 | 0.333566189 | 0.570635855 | 0.570549031 |
| Repaired physical PPI + Joung | 0.333911449 | 0.333550026 | 0.570592523 | 0.570507288 |
| Repaired physical PPI + rewired Joung | 0.333907902 | 0.333535403 | 0.570540547 | 0.570467432 |

| Configuration | Seed 123457 HOLD | Seed 123458 HOLD | Seed 123459 HOLD |
|---|---:|---:|---:|
| Historical | 0.570738316 | 0.571705103 | 0.569654405 |
| Restart only | 0.570592284 | 0.571643174 | 0.569456279 |
| PPI only | 0.570635855 | 0.571426868 | 0.569584370 |
| PPI + Joung | 0.570592523 | 0.571384728 | 0.569544613 |
| PPI + rewired Joung | 0.570540547 | 0.571372986 | 0.569488764 |

All five arms select epochs 60, 40 and 40 for the respective seeds. HOLD was not used to change these selections.

The main contrasts are:

| Candidate minus reference | Mean paired HOLD change | Conditional 95% interval |
|---|---:|---|
| Restart only minus historical | -0.000135412 | [-0.000404752, +0.000007978] |
| Repaired PPI only minus restart only | -0.000014863 | [-0.001031853, +0.001216527] |
| PPI + Joung minus PPI only | -0.000041758 | [-0.000156785, +0.000067483] |
| PPI + Joung minus PPI + rewired Joung | +0.000039828 | [-0.000043490, +0.000165081] |

Intervals resample perturbations jointly across the three fixed models, with 10,000 draws, conditional on the trained models; they are not adjusted for repeated developmental use of HOLD. Tiny differences between the change in separately rounded aggregate means and paired score-vector means are float32 aggregation arithmetic.

Replacing the old feature by restart-only nearly reproduces prediction performance. This agrees with the prior operator audit: it does not establish that direct regulatory information is useless or that a more appropriate Joung response representation cannot help. Neither the fixed 50/50 repaired mixture nor the particular thresholded, catalog-restricted Joung source provides a demonstrated incremental HOLD benefit here.

## What was changed and what was held fixed

Only the `grn_ppr_src` block entering grouped ridge changed. Gene-family, PPI spectral and CORUM arrays remain unchanged, as do the 1,427 FIT / 357 TUNE / 273 HOLD axes, response basis, frozen ridge target64, observed FIT response keys, full donor bank, control predictions, predicted gene shift, grouped ridge penalties and asymmetric Hopfield recipe. The adapter uses Q=[0,0,Family64], K=[0,observed FIT Response64,Family64], original donor-KL training and 90 optimizer updates.

The graph uses the original ordered 2,057-gene catalog and the corrected native PPI edge archive **c5d280dcdafed133e5438bd20599b3a9eef64fad28a2085148fa4884c5e591f2** from run **01M38N4WY7C9VRB6AQ1A1TVB1J**, stage `build_ppi_union`. Valid nonself pairs are collapsed into a symmetric binary graph with **93,608 unique undirected edges**. No new identifier mapping, graph expansion, or PPI compression implementation is introduced. Original catalog-dependent mapping limitations remain a separately documented repair target.

The Joung input is the existing signed thresholded response matrix **c1bfa7e97b2237957434e1fa74eb0ae51eaac300662d7da44d23bb6e40e78388**. Its signs are retained in the saved evidence artifact, while absolute magnitudes enter this first repair as predeclared. It is not relabeled as direct K562 regulation. All graph controls use identical original source restart distributions; reverse-view diagnostics use identical original reverse restart distributions.

The repair rejects signed probability-transition inputs, removes self edges before modality normalization, divides by actual positive row sums, redistributes empty-modality mass onto the available modality, and adds explicitly numerical self loops only on fully dangling transition rows. The new domain implementation is `src/rico/domain/grn_recovery.py`.

PPR keeps alpha=0.15 and 30 finite iterations. Output compression is the recorded PyTorch low-rank projection, seed 42, dimension 256 and five power iterations, not the custom expanded-graph solver. Source and sink are independently normalized forward and reversed transitions. Ripple symmetrizes the repaired transition, excludes numerical dangling loops, and sums four normalized walk powers with damping 0.5. Only source is consumed in this prediction experiment.

## Operator repair checks

Original source, sink and ripple feature arrays were regenerated from their native source artifacts and reproduce exactly. The baseline's GRN-source values were explicitly checked against the native source artifact, not inferred from its filename. The original sink embedding also equals the restart-only sink embedding exactly; the old ripple remains zero.

| Repaired operator | Biological active outgoing rows | Biological transition entries | Numerical dangling self loops |
|---|---:|---:|---:|
| PPI only, forward | 2,015 | 187,216 | 42 |
| PPI + Joung, forward | 2,016 | 189,993 | 41 |
| PPI + Joung, reverse | 2,018 | 189,993 | 39 |

The previous accepted forward transition had only one active outgoing row. The repaired PPI+Joung forward transition has maximum row-mass error **2.384185791015625e-7**, retains every positive biological input connection and has no negative transition entries. After 30 iterations its source fixed-point maximum row-L1 residual is **5.874197768207523e-7**, and its sink residual is **6.921376098034671e-6**. These are measured residuals, not an unsupported assertion of exact convergence. Numerical dangling loops are not counted as biological interactions.

The repaired ripple is nonzero on **2,019 uncompressed rows**, rather than entirely zero. Its compressed relative numerical rank is 256. Exact-nonzero compressed row counts can include floating-point remnants on theoretically zero rows and are not interpreted as biological coverage. Forward/reverse chain tests, sparse/dense agreement, negative-input rejection, subunit-weight normalization, positive-edge retention and isolated-node behavior all pass.

The directed Joung null uses seed 71817 and **30,050 accepted swaps**. Each named node's incoming and outgoing degree is preserved exactly. **2,101 of the original 3,005 edges remain** under this constrained null (approximately 70%); it is a partial disruption and one finite chain, not an independent or uniformly random regulatory network. This limits how strongly the small real-versus-null difference should be interpreted.

Relative Frobenius change of the final Family64 identity versus historical is approximately 0.002459 for restart-only and 0.025638, 0.025641 and 0.025860 for PPI-only, PPI+Joung and PPI+rewired-Joung respectively. The graph changes do reach the downstream input, but this diagnostic does not attribute a particular performance change to any one identity coordinate.

## Verification, failure recovery and scope

The first submission **36109533637** completed feature construction but stopped before training because PyYAML could not serialize PyTorch's string-subclass version object. The repair converts that metadata field to a plain string; no mathematical operator, hyperparameter or input changed. Completed run 36109862564 reuses the existing source materializations and reproduces the feature construction under the corrected receipt writer.

All three historical adapter checkpoints reproduce their selected tensors exactly. Unchanged-prior ridge regeneration was separately checked against historical descriptors with the previously used numerical tolerance. In a fresh process, all **15 source/sink/ripple feature arrays**, all **five identity packs**, the directed null and all **15 HOLD prediction matrices** reconstruct exactly. Independent NumPy float64 correlations agree with the reported scores. Every prediction was saved before observed HOLD truth was opened. The downloaded ZIP was checksum-checked, and its 177 prepared-artifact hashes, 15 checkpoint hashes, 15 prediction hashes and verified summary digest were checked again.

This completes the first mechanical repair comparison. It does **not** test curated DoRothEA/CollecTRI context, raw unthresholded Joung response signatures, their separate-regularization combination, K562 chromatin context, global identifier repair or node expansion. Those remain separate contrasts in the execution plan.

## Saved artifacts and immutable provenance

Actions artifact **10851814630**, `grn-recovery-comparison-36109862564`, has archive SHA-256 **25a6161cb6abb66703a43ca184a25a46e9b9f1b7152de92c841d1d3fc75001e4**.

Verified summary SHA-256: **6e2504b03a6dc6b6e5d490d613ef476f7d33f8b80f7b9729c7b14b1a63e6c583**.

Viper Cloud owner **pvd232**, workspace **rico_rebuild**, bucket **mantra-mlfg-prod-uscentral1-8e7a**, prefix **viper**. Snapshot revision:

`5480fe7e3ebf4d84aac2de99defc6699068fb5b6c244a39dd48a180df926b8b7`

Publication manifest: `experiments/grn_recovery/first_comparison/36109862564/publication_manifest.json`, SHA-256 **10c5a5dd822d5f12ab7dc8d7cd7f657bc2146d18e0b1f8274c4f76d682895754**. All **260 cloud files** were verified. The snapshot includes the YAML plan and resolved execution receipt, native input references, original/repaired operators and embeddings, null construction, ridge identities, checkpoint selections, predictions, scores and verification receipts. Standalone Actions execution is explicitly recorded as `native_viper_stage_execution=false`.

The earlier PPI-reproduction and identifier-investigation snapshot remains separately pinned by `archive/provenance/ppi_reproduction_and_identifier_repair.v1.cloud.yaml`.
