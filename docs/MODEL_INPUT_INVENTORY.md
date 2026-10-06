# MIL and Hopfield input inventory

The final MIL and Hopfield models share the same perturbation population,
response genes, matched population responses and main Family64 representation.
MIL additionally uses cell-level observations and biological evidence graphs.
This inventory follows the saved October 5 zero-correction inputs and their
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
cells with similar states. The saved population anchors come from the QC-selected
treated population; the final response means include all original treated cells.
The training response is the treated mean minus its matched-control anchor.
The evaluation target is the treated mean minus the global control mean.
MIL also receives matched cell residuals, aligned to the population anchor.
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

## Physical interactions and complexes

The following downloads supply the physical-interaction union. The separate
ComPPI localization file supports interpretation of its interaction records.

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

The physical union supplies **PPI112** for MIL through row normalization and
FIT-fitted PCA, and a separate **128-coordinate PPI representation** for control
prediction through centered spectral compression. The
[MIL identity builder](../src/rico/priors/mil_identity.py) defines the former.
CORUM supplies a separate
**128-coordinate complex representation** for control prediction and complex
memberships for MIL's process graph. The
[control fit](../src/rico/priors/control.py) combines annotation, PPI and CORUM
blocks against the FIT control target to produce its own Family64 coordinates.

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

The two saved source lists are the consolidated machine-readable references:
[MIL](../experiments/control_correction_comparison_20261005/mil_zero.sources.json)
and [Hopfield](../experiments/control_correction_comparison_20261005/hopfield_zero.sources.json).
Each entry identifies its producing run, output name and storage location.
The **six shared entries refer to exactly the same producing runs and outputs**:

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
the annotation matrix remains upstream of Family64. Saved source lists retain
the original assembly references. MIL also records `benchmark_split` and
`benchmark_truth` separately.

Hopfield's source list adds `raw_atlas`, `slim_atlas` and `control_state` for
benchmark-truth construction. Its
[declaration](../src/rico/plans/hopfield_sources.py) separates those from the six
model-dataset inputs. HOLD outcomes remain outside the training response bank;
both final models use the same saved HOLD benchmark truth and gene order.

The [MIL input configuration](../configs/inputs/mil.json) identifies the final
zero-correction assembly. The [Hopfield model pointer](../models/asymmetric_hopfield.json)
identifies the exact inputs in each saved run; the general
[Hopfield input configuration](../configs/inputs/hopfield.json) still describes
the earlier distribution-correction assembly. The
[benchmark index](../benchmarks/current.json) identifies the final model records.

Original downloads and derived outputs reside in their producing Viper run
artifacts, including cloud storage references in the source lists. Repository
`configs/inputs/` files describe those references; their local `inputs/…` paths
describe where a consuming run materializes them. Large tensors are stored as
artifacts rather than checked into Git.
