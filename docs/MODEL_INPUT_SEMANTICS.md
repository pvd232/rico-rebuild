# What the 21 model inputs mean

The [inventory](MODEL_INPUT_INVENTORY.md) identifies sources and artifacts.
This review explains their contents, transformations and model uses, following
the current [MIL](../configs/inputs/mil.json)
and [Hopfield](../configs/inputs/hopfield.json) input lists and the
[MIL source record](../experiments/string_interactions_20261006/sources.json). It reviews definitions and consumers; it makes no new
performance or ablation claim.

There are 1,703 FIT, 82 TUNE and 272 HOLD intervention genes. Each predicted
response has 5,000 ordered gene values. The 21 names combine model inputs,
reconstruction dependencies and evaluation inputs, rather than 21 independent
biological measurements.

## Expression, identity and population

### 1. `raw_atlas`: original cell measurements

The Atlas contains cell-by-gene RNA counts, perturbation assignments and
identifiers. Intervention genes identify which gene was targeted; response
genes identify whose expression is predicted. These are different axes.
Reconstruction normalizes each cell using its full-library total before
selecting the 5,000 response genes. All original treated cells for included
interventions supply the final means. The networks consume derived responses.
[Population builder](../src/rico/domain/response_populations.py).

### 2. `slim_atlas`: selected, normalized cells

The slim H5AD retains every treated cell. Only non-targeting controls
determine the QC intervals. For each of log1p library size, log1p detected
gene count and the fraction of counts in the 20 most expressed genes,
a control must lie within five median absolute deviations of the control
median. We keep the original cell order and normalize each retained cell
to 10,000 counts before applying log1p.

The projection stage fits control, FIT and TUNE cells together against
one program bank. A missing FIT or TUNE projection stops matching.
HOLD cells remain outside that projection. The earlier all-treated
experiments restored omitted treated cells from the raw atlas and used
a different reference population to estimate the QC intervals.
[Atlas builder](../src/rico/domain/atlas.py),
[population reconstruction](../src/rico/domain/response_populations.py).

### 3. `catalog`: canonical gene identities

The catalog links 2,057 intervention genes to HGNC identities, symbols,
aliases and external identifiers. It makes protein-accession edges,
symbol-based embeddings and perturbation responses refer to the same gene.
It carries identifiers rather than response values. Catalog order differs
from split order; consumers join by identity before assembling tensors.
Matching shapes alone would permit a silently permuted prior.
[Identity builder](../src/rico/domain/identifiers.py),
[alignment checks](../src/rico/domain/mil/source_inputs.py).

### 4. `partitions`: intervention assignments and order

This artifact lists the accepted FIT, TUNE and HOLD perturbations. The split
is by intervention gene, not a random allocation of individual cells. FIT
supplies supervised fitting, TUNE supplies model selection and HOLD supplies
evaluation outcomes. The original declaration contains names and order without
expression values. Builders require disjoint partitions and available genes.
[Partition source](../configs/inputs/model_partition_source.json),
[split type](../src/rico/domain/control_state.py).

### 5. `control_state`: observed cell-state coordinates

These per-cell coefficients project expression onto the control-derived
program bank using nonnegative least squares. They describe cells relative
to control expression programs. Whitened distances between these coordinates
define optimal-transport matching of treated cells to controls. The artifact
also identifies the controls used for the global mean. These observed
coordinates are distinct from the gene-level control predictor's predictions.
[Projection](../src/rico/domain/control_state.py),
[matching](../src/rico/domain/response_populations.py).

### 6. `population_responses`: matched effects and scoring outcomes

The artifact contains **1,785 × 5,000** FIT/TUNE arrays with two meanings:

- `residuals`: original treated mean minus its all-treated OT control anchor.
- `global_control_truth`: original treated mean minus the global control mean.

Matched effects organize response representations and donor values. Reported
scores use global-control truth. The final zero variant adds no shift between
these references. MIL also supplies global-control FIT outcomes as gene-space
loss targets; Hopfield's reconstruction loss uses matched FIT responses.
Shared inputs therefore coexist with different training objectives.
[Response definitions](../src/rico/domain/response_populations.py),
[MIL consumer](../src/rico/domain/mil/source_inputs.py),
[Hopfield training](../src/rico/domain/hopfield/asymmetric/training.py).

## Fitted representations and cell observations

### 7. `response_geometry`: MIL response coordinate frames

FIT matched responses define a **5,000 × 128** orthogonal basis. Projected
responses supply a shared 64-dimensional family target for both biological
representations, a 64-dimensional response target, and a 128-dimensional anchor frame. The
artifact retains transformations, FIT normalization moments and cell-based
reliability estimates. These coordinates compress measured effects; they are
not identified pathways. The geometry also supplies supervision for main
Family64 and the separate control Family64.
[Geometry builder](../src/rico/domain/response_geometry.py).

### 8. `cell_pool`: individual-cell evidence for MIL

Each FIT treated cell contributes a matched residual projected into the
64-dimensional response frame and standardized using FIT cell moments.
Offsets group rows by intervention. Saved farthest-cell indices support
deterministic sampling of diverse observations within each group. MIL's
cell teacher learns from these cell groups. Hopfield uses population donor
responses: one pool row represents a cell; one donor row represents an
intervention's mean effect.
[Pool construction](../src/rico/domain/response_geometry.py),
[teacher and sampling](../src/rico/domain/mil/teacher.py).

### 9. `memberships`: explicit biological annotations

The **2,057 × 6,757** binary matrix records **676 HGNC groups, 5,628 GO terms
and 453 keywords**. A one records an assigned membership; a zero records no
assignment, without establishing biological absence. GO covers molecular
function, biological process and cellular component. The keyword vocabulary
excludes terms shared by more than 30% of catalog genes. These memberships
supply the main and control Family64 fits. The redundant copy has been removed
from MIL's dataset assembly and current input configuration. The matrix remains
an upstream source for fitting those coordinates; it contributes to the network
through them. Historical run records retain their original input lists.
[Annotation builder](../src/rico/stages/priors/modern_annotations.py),
[membership rules](../src/rico/priors/modern_annotations.py).
The [assembly](../src/rico/domain/mil/source_inputs.py) and
[model plan](../src/rico/plans/mil.py) establish this consumer boundary.

### 10. `family`: response-supervised gene coordinates

Main Family64 maps those annotations to **64 coordinates per intervention**
through ridge regression against the FIT response target. Standardization,
coefficient fitting and output scaling use FIT rows; the transform applies
to TUNE and HOLD annotations. These are learned annotation features in a
response-informed space, rather than 64 named gene families. MIL's teacher,
student and proxies share the fit, and Hopfield queries use it. PPI and CORUM
belong to the separate control fit, not main Family64.
[Family builder](../src/rico/stages/priors/family.py),
[ridge transformation](../src/rico/priors/supervised_family.py).

### 11. `dictionary`: signed response programs

FIT matched responses supply 210 SVD directions. Signed soft-thresholded
coefficients initialize a ridge-fitted **5,000 × 210** decoder. Hopfield then
re-encodes observed responses against the gene-centered decoder with ridge
regularization, retaining **1,703 × 210** coefficients. These supply donor
keys and the response teacher; retrieved values remain measured 5,000-gene
matched responses. MIL uses coefficient energy to scale gene-space MSE.
Programs can contain positive and negative values; they differ from the
nonnegative control-program bank.
[Dictionary fit](../src/rico/domain/response_programs.py),
[encoding](../src/rico/domain/hopfield/dataset.py),
[donor preparation](../src/rico/stages/hopfield/preparation.py).

### 12. `control_components`: predicted context and zero correction

The separate control Family64 combines annotation, physical-PPI and CORUM
blocks against the same all-treated FIT response target and whitening frame
as main Family64. Its PPI penalty multiplier is 0.125 and final scale is 1.4;
[the comparison](CONTROL_FAMILY64.md) records the remaining differences.
A learned MLP predicts probabilities
over 64 control clusters. MIL standardizes them using FIT moments and retains
them as conditioning features. The final artifact preserves this predictor
while setting `shift` and `hopfield_shift` to zero. Hopfield reads those
shifts and does not consume the MLP context. Predicted cluster probabilities
are distinct from observed per-cell control-program coefficients.
[Control fit](../src/rico/priors/control.py),
[zero construction](../src/rico/domain/control_predictor.py),
[MIL conditioning](../src/rico/stages/mil/control.py).

## MIL biological evidence

### 13. `ppi112`: compressed interaction profiles

STRING v12.0 human functional associations supply a weighted gene-by-gene graph.
Combined scores ≥700 become weights divided by 1,000; duplicate gene pairs use
the maximum confidence, and self edges are omitted. Row normalization, FIT column
standardization and FIT-fitted PCA yield 112 coordinates per gene. MIL combines
them with Family64 into a **176-coordinate identity** and uses cosine top-four
interaction neighbors in its graph. A coordinate is a compressed association
profile; the original STRING score expresses confidence rather than effect size.
STRING replaces the provider-union features without concatenating them. The
separate control PPI128/CORUM128 inputs remain unchanged.
[STRING construction and coverage](../experiments/string_interactions_20261006/README.md),
[PPI112 fit](../src/rico/priors/mil_identity.py),
[MIL use](../src/rico/domain/mil/source_inputs.py).

### 14. `genept`: text-derived gene features

Saved GenePT GPT-3.5 embeddings have 1,536 coordinates. The builder joins
symbols, unit-normalizes embeddings and fits 64-dimensional PCA using covered
FIT genes. Covered query genes receive the same projection and scaling;
missing embeddings receive zero rows and a coverage flag. MIL uses these
features in evidence neighborhoods. They supply information from an external
text model rather than K562 expression measurements.
[GenePT builder](../src/rico/priors/genept.py),
[graph consumer](../src/rico/domain/mil/source_inputs.py).

### 15. `signed_edges`: directed regulation with sign

Each edge identifies a regulator, target and activation or inhibition sign.
The stricter graph accepts signed DoRothEA A/B evidence and CollecTRI evidence
with at least two sign-specific resources, including one curated resource.
These signs come from external evidence. MIL creates separate forward and
reverse message relations for activation and inhibition. A reverse
computational relation lets a target inform its regulator representation;
it does not assert reverse biological regulation.
[Selection](../src/rico/priors/curated_regulation.py),
[relation construction](../src/rico/domain/mil/source_inputs.py).

### 16. `unsigned_edges`: broader regulatory adjacency

This graph includes every parsed DoRothEA edge and every signed CollecTRI
edge. “Unsigned” means that the artifact supplies adjacency without signs;
it overlaps the signed graph. MIL merges both by ordered regulator–target
pair. A uniquely supported positive or negative sign determines a signed
relation; absent or conflicting signs produce an unsigned relation. An
unsigned copy therefore does not erase a supported sign.
[Provider fusion](../src/rico/priors/curated_regulation.py),
[consumer classification](../src/rico/domain/mil/source_inputs.py).

### 17. `depmap`: external coessentiality

DepMap 24Q4 Chronos gene-effect values describe gene-disruption fitness effects
across external cell lines. The builder joins exact Entrez IDs, requires 90%
observed-line coverage and computes pairwise-complete Pearson correlations.
Positive top-20 neighbors form a symmetrized binary graph. An edge means
similar fitness-dependency profiles, without establishing physical binding
or directed regulation. MIL gives it a distinct relation type.
[DepMap builder](../src/rico/priors/depmap.py),
[relation consumer](../src/rico/domain/mil/source_inputs.py).

### 18. `process`: intervention exposures to processes

Reactome reaction roles, CORUM complexes and MitoCarta memberships specify
which genes participate in processes and their roles. The compiler creates
sparse gene–process–role exposures and fits process sharing using FIT
intervention support. Required physical components use maximum-loss logic;
alternatives use mean-loss logic. These are authored rules for translating
disruption into process exposure, rather than measured post-perturbation
process activity. MIL consumes the exposures and groups in its mechanism graph.
[Process compiler](../src/rico/priors/process_exposures.py).

### 19. `regulatory`: gene-linked chromatin evidence

ENCODE enhancer–gene links and cCRE intervals define topology and measured
support. Saved AlphaGenome outputs supply predicted ATAC, histone and
TF-binding profiles for region and surrounding-context views: **317 channels
over 16 bins** per view. The older gene cache supplies coordinates. FIT-linked
regions determine normalization and occupancy thresholds. Predicted occupancy
connects regulators to regions, and enhancer links connect regions to genes.
MIL builds regulatory neighborhoods from this evidence. Measured support and
predicted tracks remain distinct fields.
[Evidence builder](../src/rico/priors/regulatory_evidence.py),
[profile alignment](../src/rico/priors/regulatory_profiles.py).

## Evaluation inputs

### 20. `benchmark_split`: evaluation selection and order

This artifact lists the 272 HOLD perturbations and their indices in benchmark
truth. It determines which prediction row corresponds to which intervention.
It carries order and selection without expression targets, separately from
the full FIT/TUNE/HOLD partition declaration.
[Benchmark construction](../src/rico/stages/response_sources.py).

### 21. `benchmark_truth`: held-out prediction outcomes

The **272 × 5,000** truth contains original treated-cell mean effects relative
to the QC-selected global control mean, with gene identities, perturbation
identities and cell counts. It uses the same reference as FIT/TUNE scoring.
Both models use the same saved HOLD truth, outside the training response bank.
HOLD has informed model development, so current scores describe development
performance rather than a fresh untouched test.
[Truth builder](../src/rico/data/response_truth.py),
[benchmark separation](../src/rico/plans/hopfield_sources.py).

## Next questions

These definitions establish what the inputs mean. Their scientific usefulness
requires separate evidence: compare matched and global-control objectives,
review Family64's supervised fit and generalization, inspect graph coverage,
and test source contributions through ablations. Saved external model outputs
also require upstream provenance and suitability review. Exclusion from the
frozen build establishes current scope, not lack of scientific value.
