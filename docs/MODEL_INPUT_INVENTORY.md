# MIL and Hopfield input inventory

The final MIL and Hopfield models share the same perturbation population,
response genes, matched population responses and main Family64 representation.
MIL additionally uses cell-level observations and biological evidence graphs.
This inventory follows the adopted October 6 all-treated OT inputs and their
builders; the [model records](ORIGINAL_SOURCE_MODELS.md) identify the frozen results.
The [semantic review](MODEL_INPUT_SEMANTICS.md) explains each of the 21 input names.

## Shared population and expression data

Both models use **1,703 FIT / 82 TUNE / 272 HOLD perturbation genes** and the
same ordered **5,000 response genes**. FIT supplies supervised fitting data;
TUNE supplies checkpoint and retrieval selection; HOLD supplies benchmark
outcomes. HOLD has informed development, so the reported scores are development
scores. The [partition source](../configs/inputs/model_partition_source.json)
preserves perturbation names and order from the accepted split, without copying
response values.

| Original input | Transformation and resulting input | Consumer |
|---|---|---|
| K562 Perturb-seq Atlas, Figshare file **35773219** | Normalize full-library counts to 10,000 counts per cell, then apply `log1p`. Retain all original treated cells for included perturbations and the 10,576 QC-selected control cells. | Both models' response construction; MIL cell pool. |
| GEARS `replogle_k562_essential`, Harvard Dataverse file **7458695** | Preserve the ordered 5,000-gene response axis. Separately select a 2,000-gene control-program panel from Atlas controls with Seurat v3. | Both models' gene axes and control matching. |
| MANTRA `IEG_CORE`, commit **83af6df07a3958307b33bcd80b93592e80acbe51** | Define immediate-early genes excluded from the control-program panel, alongside mitochondrial, ribosomal, globin and MALAT1 exclusions. Response-axis genes remain intact. | Control-program discovery. |

Source identities and panel rules are defined in the
[Atlas plan](../src/rico/plans/atlas_foundation.py),
[gene-panel plan](../src/rico/plans/gene_panels.py) and
[configuration](../src/rico/config.py).

Control expression is adjusted for mitochondrial fraction and immediate-early
gene score, then shifted to nonnegative values. Consensus nonnegative matrix
factorization (cNMF) supplies a control-program bank. Projecting cells into that bank supplies control-state
coordinates for optimal transport (OT), which matches treated cells to control
cells with similar states. Both FIT and TUNE anchors use all original treated
cells, matched to the fixed QC-selected controls.
The training response is the treated mean minus its matched-control anchor.
The evaluation target is the treated mean minus the global control mean.
MIL also receives each treated cell’s expression minus its own OT-matched
control expression.
These operations are defined in the
[control-program builder](../src/rico/domain/control_programs.py) and
[response builder](../src/rico/domain/response_populations.py).

## Gene identities and biological annotations

| Original input | Transformation and resulting input | Consumer |
|---|---|---|
| HGNC complete set, retrieved **2026-09-17** | Join symbols, aliases, Ensembl, Entrez and UniProt identifiers into the canonical 2,057-gene catalog. HGNC gene groups also supply annotation memberships. | Both models; identity joins for every prior. |
| **33 saved UniProt REST responses** | Join GO molecular function, biological process, cellular component and selected keyword memberships. Combined with HGNC groups, these form **6,757 binary annotation columns**. | Shared main Family64; separate control Family64. |

The [gene-catalog plan](../src/rico/plans/identifiers.py) defines identity
construction. The [UniProt source list](../configs/priors/uniprot_feature_sources.json)
records each request, response digest and byte count. The
[annotation builder](../src/rico/priors/modern_annotations.py) retains complete GO
memberships and omits keywords shared by more than 30% of catalog genes.

Main Family64 fits those annotation columns to a 64-dimensional response target
using FIT perturbations. The resulting gene coordinates serve MIL's teacher,
student and proxies, and Hopfield's queries. Main Family64 uses the annotation
block alone. Its [builder](../src/rico/stages/priors/family.py) records the
annotation, response-geometry and catalog identities.

## Functional associations, physical interactions and complexes

MIL uses the STRING v12.0 human functional-association network for its interaction
features. Exact HGNC and Ensembl identifiers and approved symbols map proteins to
the gene catalog. Combined scores ≥700 become weights divided by 1,000; duplicate
gene pairs take the maximum weight, with self edges omitted. The resulting
undirected graph contains **43,135 gene pairs**. The [STRING record](../experiments/string_interactions_20261006/graph/string.json)
retains source hashes and FIT/TUNE/HOLD coverage.

The following downloads still supply the separate control predictor
physical-interaction union. ComPPI localization features remain in that union.

| Source | Recorded version |
|---|---|
| BioGRID | **4.4.245** |
| IntAct | Saved **2026-07-17** release |
| HuRI | Saved historical download |
| APID | Retrieved **2026-07-17** |
| Complex Portal | Saved **2026-07-17** release |
| ComPPI interactions and localizations | Retrieved **2026-07-17** |
| CORUM complexes | Pathway Commons **v12**, normalized complex XML |

The [source catalog](../configs/priors/source_catalog.json) records the download
files and their identities; the
[interaction bindings](../configs/inputs/interaction_source_artifacts.json)
identify the exact downloaded artifacts used by the
[interaction builder](../src/rico/priors/interactions.py).

STRING supplies **112 interaction coordinates** for MIL through row normalization,
FIT-column standardization and FIT-fitted PCA. The provider union supplies a
separate **128-coordinate PPI representation** for control prediction through
centered spectral compression. The
[MIL identity builder](../src/rico/priors/mil_identity.py) defines the former.
CORUM supplies a separate
**128-coordinate complex representation** for control prediction and complex
memberships for MIL's process graph. The
[control fit](../src/rico/priors/control.py) combines annotation, PPI and CORUM
blocks against the same all-treated FIT response target as main Family64.
Its PPI block has ridge multiplier 0.125; annotation and CORUM use 1.0.
The final coordinates are scaled by 1.4. The cluster labels and decoder remain
separate from this response-supervised representation.

For the final models, the shared `control_components` artifact retains that fit
and its learned predictor, while setting `shift` and `hopfield_shift` to zero.
**MIL consumes the learned control conditioning. Hopfield consumes only the
zero expression shifts from this artifact.** The defining consumers are
[MIL assembly](../src/rico/domain/mil/source_inputs.py) and
[Hopfield assembly](../src/rico/stages/hopfield/sources.py).
Joung perturbation responses are excluded from both branches.

## Additional MIL sources

| Original input | Transformation and resulting input |
|---|---|
| GenePT, Zenodo record **10030426**, `data_embedding.zip` | Saved GPT-3.5 gene embeddings: join symbols, normalize vectors, fit PCA on covered FIT genes and produce 64-coordinate text features. These are external model outputs. [Source](../configs/inputs/genept_source.json), [builder](../src/rico/priors/genept.py). |
| DoRothEA/OmniPath and CollecTRI, retrieved **2026-09-17** | Compile curated directed regulation into a broad unsigned adjacency and a stricter signed activation/inhibition graph. The two graphs overlap. [Bindings](../configs/inputs/mil_regulation_source_artifacts.json), [builder](../src/rico/stages/priors/curated_regulation.py). |
| DepMap **24Q4 Public**, file **51064667** | Join exact Entrez IDs; calculate positive gene-effect correlations across external cell lines; emit coessentiality edges. [Source](../configs/inputs/depmap_source.json), [builder](../src/rico/priors/depmap.py). |
| Reactome **97** BioPAX, MitoCarta **3.0**, CORUM v12 and saved Ensembl **116** transcript-parent lookups | Compile reaction roles, complex membership and mitochondrial pathway membership; fit process-sharing features on FIT interventions. [Downloads](../configs/inputs/process_sources.json), [builder](../src/rico/priors/process_exposures.py). |
| ENCODE **ENCFF431MXT** enhancer–gene links and **ENCFF286VQG** cCREs | Build genomic region–gene topology, measured accessibility/acetylation features and cCRE support. [Sources](../configs/inputs/regulatory_evidence_sources.json), [builder](../src/rico/priors/regulatory_evidence.py). |
| Saved AlphaGenome gene-coordinate cache, region profiles, track metadata and binding mapping, recovered **2026-09-30** | Align predicted ATAC, histone and TF-binding profiles by genomic coordinates. Fit profile normalization and occupancy thresholds on FIT-linked regions. The gene cache supplies coordinates; profiles are saved external model outputs. [Sources](../configs/inputs/regulatory_evidence_sources.json), [profile builder](../src/rico/priors/regulatory_profiles.py). |

The reconstruction downloads the saved GenePT embeddings, AlphaGenome outputs
and Ensembl lookup responses. It rebuilds their RICO transformations; generating
those upstream model outputs or lookup responses again is outside this rebuild.
The prior catalog contains the 11 current HGNC, interaction, complex and curated
regulation sources. The remaining downloads are defined in the source manifests
linked above.

## Assembled inputs and provenance

The current prepared input lists are [MIL](../configs/inputs/mil.json) and
[Hopfield](../configs/inputs/hopfield.json). Their shared upstream inputs are
listed for [MIL](../experiments/control_target_repair_20261006/shared_inputs.json)
and [Hopfield](../experiments/treated_qc_ablation_20261006/shared_inputs.json).
The original downloads, unchanged biological priors and training settings are
identified in the [MIL source record](../experiments/control_target_repair_20261006/sources.json).
These six upstream input names occur in both models. The response values, gene
axes, main Family64 and dictionary tensors remain identical. MIL now uses the
repaired control predictor and removes unused QC fields from its population and
geometry packages; dictionary metadata records the changed population file hash.
Hopfield retains its existing inputs and consumes only the zero control shift.

| Shared entry | Derived input and use |
|---|---|
| `catalog` | Canonical gene identities and joins. |
| `partitions` | Ordered FIT, TUNE and HOLD perturbations. |
| `population_responses` | Matched responses and global-control targets on the shared gene axis. |
| `family` | Main Family64 gene coordinates. |
| `dictionary` | FIT-fitted signed **210-program** response dictionary. Hopfield consumes its coefficients and decoder; MIL uses its coefficient scale in the gene-space MSE scale. |
| `control_components` | Retained control predictor plus zero added expression shifts, consumed as described above. |

MIL additionally binds `response_geometry`, `cell_pool`,
`ppi112`, `genept`, `signed_edges`, `unsigned_edges`, `depmap`, `process`
and `regulatory`. Response geometry supplies the FIT-fitted response frame,
cell projections and target coordinates; it is distinct from the signed
210-program dictionary. The
[MIL declaration](../src/rico/plans/mil_sources.py) enumerates the 15 current
assembly inputs. The redundant `memberships` package copy has been removed;
the annotation matrix remains upstream of Family64. The experiment source record retains
the original assembly references. MIL also records `benchmark_split` and
`benchmark_truth` separately.

Benchmark truth remains separate from model-dataset inputs. Both models use
the same saved HOLD outcomes and gene order. The current input configurations
identify remote file locations; locally copied checkpoints and predictions are
indexed in the [MIL artifact record](../experiments/mil_string112_certification_20261006/artifact_index.json)
and [Hopfield artifact record](../experiments/hopfield_certification_20261007/artifact_index.json).
Full tensors remain on the `rico-source-l4-uswest4c` VM’s persistent disk.
The [benchmark index](../benchmarks/current.json) identifies the adopted scores
and checkpoint pointers. Both models select independently confirmed native
checkpoints. Hopfield's current manifest lists six prepared training inputs:
`fit_data`, `queries`, `validation`, `keys`, `teacher`, and `calibration`, plus
separate benchmark split and truth. The tensors retain the shared upstream fits
described above. Its [download bundle](../configs/inputs/hopfield_frozen_bundle.json)
records immutable cloud objects and expected hashes; its
[acquisition record](../experiments/hopfield_certification_20261007/acquisition.json)
links the native download run and input references used for certification.
