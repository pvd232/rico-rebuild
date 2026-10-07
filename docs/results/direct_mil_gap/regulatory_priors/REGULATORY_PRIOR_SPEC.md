# Regulatory prior specification for RICO

**Implementation scope:** [PLAN_RECONCILIATION.md](PLAN_RECONCILIATION.md) audits the agreed mechanism plan against the actual runtime. The AG omission is corrected, but downstream RNA-target/stress/activity integration remains incomplete. The short AG/process check is not completion of this specification.

Dated 2026-09-30. This specification combines the supplied catalogue, verified source documentation and the current connectivity audit. It defines a broad process-aware prior collection and two external-information settings. The companion [source registry](../../../../archive/reports/direct_mil_gap/regulatory_priors/source_registry.json) contains 59 entries, including supporting annotations, inherited-input audits and one FIT-learned model component.

**The main change is to represent the activities carried out by cellular machinery and their possible routes to expression.** Complex membership, binding, biochemical regulation and measured perturbation responses retain separate meanings. Unknown effects remain learnable from FIT.

Status: source curation and integration design completed. New source payloads have not been ingested, new connectivity has not been measured, and no training experiment was launched. Priorities below are proposed choices based on current gaps. Database existence or a plausible mechanism does not establish incremental coverage.

## The current gaps

The audited graph is pinned at SHA-256 `e5706e3a06621f8b94fb6768da4db47031ce32f43f4b2b7203eba81f7607d782`; the local code revision inspected is `d32031d8`. Source: [connectivity audit](../regulatory_gpu_resident/CONNECTIVITY_AUDIT.md) and [graph receipt](../../../../archive/reports/direct_mil_gap/regulatory_gpu_resident/connectivity/graph_receipt.json).

| Split | Interventions | Usable candidate paths | Disconnected |
|---|---:|---:|---:|
| FIT | 1,703 | 462 | 1,241 |
| TUNE | 82 | 25 | 57 |
| HOLD | 272 | 59 | 213 |

Among disconnected FIT interventions, 1,176 already have AlphaGenome context and 537 have CORUM membership. There are 942 with no outgoing relation and 299 with outgoing relations that fail to reach an allowed terminal output. Increasing propagation depth cannot fix a node with no outgoing relation.

The audit counts candidate paths under its existing signaling grammar. Its complex aggregation uses an assumed mean over members. These counts do not certify causal effects in K562.

| Overlapping HGNC group | Disconnected FIT / all FIT in group |
|---|---:|
| Mitochondrial ribosomal proteins | 46 / 47 |
| Large cytosolic ribosomal proteins | 34 / 37 |
| Small cytosolic ribosomal proteins | 22 / 23 |
| Spliceosomal C complex | 23 / 26 |
| Spliceosomal P complex | 23 / 25 |
| SSU processome | 19 / 20 |
| Ribosome biogenesis factors | 16 / 18 |
| Nucleoporins | 16 / 20 |
| Protein phosphatase 1 regulatory subunits | 17 / 29 |
| RNA binding motif containing | 40 / 51 |

**Family64 correction:** the current expanded builder explicitly selects gene-family, CORUM and GO inputs. Joung is absent from that Family64 and from the shared biological identity supplied to the current teacher. The September 27 registry describing mixed Joung information is historical. Verified in [the current builder](../../../src/rico/experiments/direct_mil_external_splits.py), [the shared identity contract](../../../../archive/reports/direct_mil_gap/intact_interactions/36387342869-1/identity_contract.json), and [the current relation loader](../../../src/rico/experiments/direct_mil_ag_relations.py).

These groups overlap. WD-repeat and armadillo-domain groups describe structural features; they should not each become a single functional activity. MicroRNA- and snoRNA-host groups require a separate locus/intervention check before assigning an RNA-mediated mechanism.

## The proposed representation

```mermaid
flowchart TD
    I["Intervention"] --> G["Gene product"]
    G --> P["Process or complex activity"]
    C["K562 context"] --> P
    P --> T["Regulator activity"]
    T --> R["Regulatory elements"]
    R --> Y["Expression response"]
    P --> Q["RNA processing and decay"]
    Q --> Y
    P -. "Effects learned from FIT" .-> Y
```

This is a model design, not a claim that every displayed connection is already supported. Each instantiated edge must identify its evidence class. A process can have a documented downstream route, a candidate route constrained by binding, a FIT-learned output map, or some combination.

A process state represents a functional activity such as splice-site recognition, RNA export, mitochondrial translation, or histone acetylation. It is more specific than a large GO parent category. Several complexes may implement a process; one protein may participate in several processes.

Keep gene product, protein activity, transcript abundance, protein site/state, complex, process, regulatory element, RNA species and metabolite as distinguishable entity types. A causal regulator-to-target relationship does not justify copying the regulator's entire knockout response into the target's prediction.

**Unknown process-to-expression effects are trainable parameters of the joint model.** They use FIT supervision and the same prediction objective as the rest of the architecture. They do not require a frozen backbone or a separate baseline-error correction target. Where evidence supplies only membership, report the final output route as learned.

Retain subunit identity and alternative complex compositions. Reactome explicitly distinguishes complexes, interchangeable entity sets, modified proteins and compartments ([data model](https://reactome.org/documentation/data-model)). Complex Portal records composition, function and evidence, and now also contains predicted complexes that require separate labels ([documentation](https://www.ebi.ac.uk/training/online/courses/complex-portal-quick-tour/what-is-complex-portal/)). These distinctions should replace the assumption that every listed member contributes an equal fraction of complex activity.

The K562 CRISPR-sciATAC study found substantial heterogeneity among subunits, including opposing accessibility effects within complexes. Shared membership therefore supports shared structure with subunit-specific effects ([study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8516442/)).

## Source families and their roles

The registry provides the import slice, limitation, proposed priority and setting policy for every entry. URLs below lead to primary documentation or source publications. Release, download terms and exact raw checksums must be recorded at ingestion.

| Source family | Import | Contribution and boundary |
|---|---|---|
| **Reactome reactions and GO-CAM** | Catalysts, inputs/outputs, active units, regulation, location and causal activity predicates | Supply detailed mechanisms and process assignments. GO-CAM availability must be measured; ordinary GO membership does not substitute for a causal predicate. |
| **CORUM, Complex Portal, FamPlex** | Complex composition, functions, variants, subcomplexes, family-versus-component relations | Recover machinery identities and assembly logic. Retain evidence for required and interchangeable components. |
| **GO molecular function/process and UniProt** | Evidence-coded functions, processes, subcellular locations and isoforms | Broader process-assignment fallback. Generic annotations carry weaker specificity. |
| **MitoCarta3.0 / MitoPathways** | Mitochondrial process and subcompartment assignments | Separate mitochondrial translation, import, RNA metabolism and respiratory assembly. |
| **EpiFactors and TcoFBase** | Chromatin activities/complexes plus context-resolved cofactor occupancy | Connect non-DNA-binding machinery to candidate locus activity. Keep occupied sites and inferred target genes distinct. |
| **ENCODE, ReMap, SCREEN and ABC** | Baseline occupancy/accessibility, candidate elements, activity/contact links | Define possible regulatory routes in K562. Trace original assays to prevent duplicated evidence. |
| **HOCOMOCO, JASPAR, ENCODE-rE2G and AlphaGenome** | Binding models, predicted enhancer-gene links and existing raw tracks | Refine a demonstrated regulatory-element bottleneck; retain prediction-training and assay provenance. |
| **ENCODE eCLIP, POSTAR3 and CisBP-RNA** | RNA-binding peaks, transcript regions, processing annotations and predicted motifs | Add candidate routes through splicing, stability and translation; binding itself supplies no expression sign. |
| **MODOMICS, snoDB, RNAcentral and miRTarBase** | RNA modifications, noncoding RNA identities, host/target relationships and assay-resolved miRNA targets | Address tRNA/rRNA maturation and justified noncoding RNA routes. Host status alone is insufficient. |
| **RNAdecayCafe** | Baseline transcript half-life estimates and uncertainty | Optional kinetic context. It does not determine the change in degradation following a knockout. |
| **SIGNOR, stable OmniPath, PhosphoSitePlus and DEPOD** | Directed mechanisms, functional PTM consequences and enzyme/site records | Connect kinases, phosphatases and regulatory subunits to activity changes. Site modification and functional sign remain separate. |
| **UbiBrowser and UbiNet** | E3/DUB substrate assertions and separately labeled predictions | Connect turnover machinery to substrate state. Ubiquitination is not universally degradative. |
| **Human-GEM, Rhea / ChEBI and locally built OmniPath Metabo/COSMOS layers** | Reaction chemistry, compartments, gene-reaction logic and metabolite-regulator interactions | Connect metabolic capacity to candidate signaling consequences. Reaction membership does not identify flux changes. |
| **CollecTRI, source-resolved DoRothEA and TRRUST** | TF/complex-to-gene assertions with source and sign | Supply terminal transcriptional relations; audit response-derived constituent data. |
| **STRING, domains, RNA memberships, Hallmark and RaMP** | Existing support features and source-resolved annotations | Support grouping and interpretation under a specific hypothesis. Domain similarity, coexpression and pathway membership do not supply a directed mechanism. |
| **UniProt PTMs** | Existing raw modified-residue records linked to activity/reaction evidence | Attach supported functional consequences to protein states. Generic PTM embeddings remain supporting features. |
| **Physical and genetic interaction resources** | Existing physical archives; typed BioGRID genetic assertions | Physical contact supports association; genetic interactions constrain combined phenotypes. Neither receives a generic expression sign. |
| **Cellosaurus, baseline CCLE/DepMap, HPA and ComPPI** | Genotype, baseline molecular state, compartment and cell-line identity | Filter or weight context feasibility. Keep quantitative perturbation fitness data in the response layer. |
| **External functional screens and footprints** | ENCODE knockdowns, KnockTF, sciATAC, Spear-ATAC, PROGENy, SPEED2, Joung, DepMap functional data and optional LINCS/Perturb-seq | Supply intervention information under the split rules below. They require experiment-level lineage before use. |

Primary anchors: [GO-CAM](https://geneontology.org/docs/gocam-overview/), [EpiFactors](https://epifactors.autosome.org/description), [TcoFBase](https://academic.oup.com/nar/article/50/D1/D391/6414596), [MitoCarta](https://www.broadinstitute.org/mitocarta/mitocarta30-inventory-mammalian-mitochondrial-proteins-and-pathways), [POSTAR3](https://pmc.ncbi.nlm.nih.gov/articles/PMC8728292/), [CisBP-RNA](https://academic.oup.com/nar/article/54/D1/D98/8306128), [SIGNOR](https://signor.uniroma2.it/about/), [Human-GEM](https://github.com/SysBioChalmers/Human-GEM), [Rhea](https://pmc.ncbi.nlm.nih.gov/articles/PMC8728268/). The registry includes the remaining references.

The published ENCODE RBP study reports K562 eCLIP coverage for 120 RBPs and depletion experiments for 235 RBPs. Those are source-level counts, not additional covered RICO interventions. The overlap with our identities and required routes remains to be measured ([paper](https://www.nature.com/articles/s41586-020-2077-3)).

**OmniPath Metabo acquisition is included now.** Its documented local builders, separate network layers, resource-level inspection and full-column export provide a controlled import path ([quickstart](https://saezlab.github.io/omnipath-metabo/quickstart/)). Pin the implementation and dependencies, build configuration, raw records, upstream resources and checksums. Start with allosteric, receptor and transporter layers; measure additional typed routes for the actual disconnected genes. Compare enzyme–reaction–metabolite content with Reactome before counting it as new evidence. The hosted preview warning does not exclude a reproducible local build. Preserve original columns before any COSMOS formatting: substrate/product stoichiometry, binding, transport and activation/inhibition are different assertions. A formatted sign is not automatically a causal regulatory sign. Deduplicate shared primary records; validate incremental contribution with layer ablations and coverage-matched controls. Metabolites need stable chemical identities and compartment labels, with unresolved stereochemistry or protonation kept explicit. This source is planned, not yet ingested.

**Other source availability:** DEPOD has a working [Bonn download endpoint](https://depod.zellbiologie.uni-bonn.de/download.php); the older Freiburg endpoint failed during review. PhosphoSitePlus bulk access returned 403; availability and reuse conditions remain unresolved. The published TcoFBase human peaks use hg19, so genome-build reconciliation is necessary.

## Coverage plan for each missing mechanism

The examples below are real disconnected identities from the current graph receipt. They are chosen from identities and annotations; their TUNE/HOLD response values were not used. Proposed mechanisms must still pass source-level verification for each gene. F, T and H indicate FIT, TUNE and HOLD.

| Gap and examples | First sources | Proposed activity and output route | What FIT still needs to learn |
|---|---|---|---|
| **Mitochondrial translation, RNA maturation and import** — HARS2 F; POLRMT/LONP1 T; MRPS14/MRPL18/TRMT10C/RARS2 H | MitoCarta, Reactome, GO-CAM, Complex Portal, MODOMICS | Specific mitochondrial activities; supported mitochondrial-stress sensing can reach ATF4 and other documented regulators | Which interventions engage a stress mechanism, their strength, and gene-specific consequences |
| **Cytosolic translation and ribosome assembly** — EIF1AX/RIOK2 F; RPL31/KRR1 T; RPS6/TSR2/WDR12 H | Reactome, CORUM/Complex Portal, GO, snoDB, MODOMICS | Separate assembly, initiation, elongation and collision states; documented stress routes plus learned process effects | Distinguish reduced translation from increased collisions; preserve feedback and subunit specificity |
| **Splicing and RNA surveillance** — PRPF40A/TRA2B F; DDX46/SF3A1/EXOSC8 T; U2AF1/SF3B2/SMG5/EXOSC2 H | Reactome, GO-CAM, CORUM, eCLIP, POSTAR3 | Spliceosome-stage activity, transcript processing, nonsense-mediated decay and exosome activity | Which RNAs change total abundance versus isoform usage; direction and strength |
| **RNA cleavage, polyadenylation, export and transcriptional termination** — THOC6/NCBP2 F; ALYREF/GLE1 T; PCF11/CPSF3 H | Reactome, Complex Portal, eCLIP, POSTAR3 | RNA maturation and export states linked to affected transcripts or a learned output program | Coupling to stability and expression; transcript specificity when binding is unavailable |
| **tRNA processing, aminoacylation and RNA modification** — POP7/GARS1 F; RTCB/THG1L T; ELP5/QARS1/DPH2 H | MODOMICS, Reactome, Rhea, UniProt, complexes | RNA maturation/charging/modification; supported translation-stress mechanisms | Which defects limit translation and when they trigger downstream transcription |
| **Chromatin, basal transcription, Mediator and Integrator** — MED9/SUPT6H F; MED10/INTS6 T; MED20/HIRA/POLR2E H | EpiFactors, Reactome, TcoFBase, Complex Portal, ENCODE | Distinct remodeling, initiation, elongation and termination activities; candidate element-to-gene routes | Locus and subunit specificity; opposite effects within a complex |
| **Nuclear pore and transport** — NUP98/CSE1L F; SEH1L/GLE1 T; NUP54 H | Reactome transport events, GO-CAM, complexes, localization | Cargo transport or RNA export where supported; shared process output where cargo evidence is incomplete | Cargo relevance and effects of transport disruption; avoid inventing links to every TF |
| **Protein folding, turnover and ER quality control** — PMPCA/SRP72 F; LONP1 T; DERL2 H | Reactome, SIGNOR, UbiBrowser/UbiNet, functional PTMs | Specific substrate states and supported UPR/proteostasis routes | Substrate-dependent effects and which stress arm is engaged |
| **Metabolism, nutrient sensing and mitochondrial bioenergetics** — SLC7A5/PGD/AHCY F; SDHC/NDUFA6 T | Human-GEM, Rhea, MitoCarta, typed OmniPath Metabo/COSMOS layers, SIGNOR | Reaction/transport capacity and supported metabolite-to-regulator routes | Direction of metabolite and flux changes; context-specific coupling to expression |
| **Phosphatase regulatory machinery** — PPP1R11/IGBP1 H | DEPOD, PhosphoSitePlus, SIGNOR, complex logic | Holoenzyme-specific substrate modification and activity state | Targeting specificity and effects of removing regulatory rather than catalytic subunits |
| **Replication, repair, chromosome segregation and division** — MCM4/NUF2 F; CDC6/PMF1 T; POLA1/POLE/ORC5/CENPE H | Reactome, GO-CAM, complex function, SIGNOR, functional PTMs | Replication/repair/checkpoint/mitotic activities and supported downstream regulators | Direct response versus changed population state; avoid collapsing everything into proliferation |
| **Vesicular trafficking, lysosome and glycosylation** — COG8/ALG2 F; GBF1/ATP6V0C T; COG2/VPS29/CHMP6/ALG13/SEC13 H | Reactome, complexes, Rhea/Human-GEM, localization | Transport, organelle and glycosylation activities; documented regulator/stress routes | Cargo or substrate specificity and expression effects when downstream priors are incomplete |

Host-gene groups get an additional locus audit: distinguish the protein function from any effect on a hosted miRNA/snoRNA. Use transcript structure, guide location, targeted promoter and intervention type. A host gene's membership is not enough to attach its hosted RNA's targets.

Remaining unannotated genes receive explicit uncertainty. Sequence/domain similarity and family information can support lower-confidence assignments with separate ablations. Do not manufacture a complete causal graph by assigning every orphan to a generic stress program.

## Machinery-to-stress mechanisms

These are a curated starting panel. Evidence for the downstream mechanism does not establish that every upstream knockout activates it.

- **Mitochondrial stress:** OMA1 → DELE1 → EIF2AK1/HRI → EIF2S1/eIF2α phosphorylation → ATF4 induction. Preserve proteolysis, protein kinase activity and translational regulation as distinct steps ([primary study](https://www.nature.com/articles/s41586-020-2078-2)).
- **Ribosome collisions:** the published ZAK/MAP3K20 mechanism links collision sensing to p38/JNK and GCN2/EIF2AK4 stress signaling. Collision state and general loss of ribosomal capacity are separate variables ([primary study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7384957/)).
- **ER stress:** retrieve source-supported IRE1/ERN1–XBP1, PERK/EIF2AK3–EIF2S1–ATF4, and ATF6 events separately ([Reactome UPR](https://www.reactome.org/content/detail/R-HSA-381119)).
- **Additional proposed panels:** source-verified proteostasis/heat-shock, energy/nutrient, oxidative, replication-damage and cell-cycle routes from SIGNOR and Reactome. Their individual edges and K562 applicability must be established during curation.

Do not hardcode a universal ribosomal-stress → p53 response in K562. Cellosaurus records a homozygous TP53 frameshift for the parent line; source-strain correspondence must be checked ([record](https://www.cellosaurus.org/CVCL_0004)). Retain independent supported responses to ribosomal disruption.

## The two information settings

**Setting A: unseen intervention responses.** Reserve the union of TUNE and HOLD gene identities across all external intervention datasets before calculating profiles, signatures, similarities, embeddings or graphs. Other external perturbations can contribute if their provenance passes. Target-task learned parameters, teacher targets, response bases and calibration use FIT only.

For the strongest unseen-intervention interpretation, this specification also filters withheld-gene accessibility, splicing, protein and quantitative fitness responses. This extension is a conservative project choice, not a universal publication requirement.

**Setting B: independent external response augmentation.** Independent external experiments may include TUNE/HOLD gene identities. Actual target Replogle evaluation samples and reprocessed copies remain excluded. Source selection and graph construction cannot use target TUNE/HOLD outcomes. Report external coverage in K562, external coverage only in other contexts, and no external response coverage separately.

| Evidence | Setting A | Setting B |
|---|---|---|
| Fixed complex membership, biochemical mechanisms, baseline binding and sequence annotations involving held-out genes | Allowed with source/context checks | Same |
| eCLIP for an RBP without perturbing that RBP in the assayed condition | Allowed, including held-out RBPs | Same |
| External expression/splicing response after perturbing a held-out gene | Exclude | Allow independent experiments and report overlap |
| External ATAC/protein/fitness response after perturbing a held-out gene | Exclude under this conservative project policy | Allow with phenotype labels |
| Experiment on an allowed external gene | Allow after source and sample-overlap checks | Allow after the same checks |
| Combination containing any reserved gene | Exclude | Allow independent experiments; retain all targets |
| Profile-derived graph, footprint or embedding | Rebuild after exclusion, or certify its full construction lineage | Allow disclosed external construction after target-sample audit |
| General curated assertion supported by historical perturbation experiments | Allowed as a mechanistic annotation; retain its supporting evidence | Same |
| Actual target TUNE/HOLD response or its reprocessed derivative | Exclude | Exclude |

The distinction is between a fixed biological assertion and computationally importing a held-out intervention's measured effects. A database name or a confidence score cannot establish this distinction. Curated resources are audited at the assertion or constituent-source level.

For drug/stimulus experiments, preserve the actual intervention and known direct targets. Under Setting A, exclude a mapped intervention involving a reserved target. Opaque mixtures or unresolved target assignments remain outside the strict construction. Do not infer that every downstream pathway member was directly perturbed.

PROGENy and SPEED2 are response-derived. Off-the-shelf footprints remain outside Setting A until their source interventions are certified or the footprints are rebuilt after exclusions. They can guide a soft learned forward map; their original purpose and coefficients do not establish forward causal effect sizes ([PROGENy](https://www.nature.com/articles/s41467-017-02391-6), [SPEED2](https://academic.oup.com/nar/article/48/W1/W307/5822960)).

### Inherited inputs require the same audit

The September 27 [prior registry](../../../../archive/configs/direct_mil_prior_registry_2026-09-27.json) describes a superseded mixed-source branch. The current expanded Family64 is built from gene-family, CORUM and GO only, and its shared identity supplies the teacher's biological input. Joung must remain excluded from Setting A unless intentionally reintroduced under the new source policy; it is not an identified active dependency of current Family64.

The [current heterogeneous protocol](../joint_hetero/PROTOCOL.md) does include DepMap functional relations. These need classification under the newly proposed strict cross-modality policy. That is separate from Family64's source composition. The control predictor also has an independently preserved upstream lineage; this review does not certify every historical control input.

Trace every inherited teacher, embedding, feature-completion model, donor artifact and checkpoint to its inputs. If Setting A removes source information, rebuild affected derivatives and any weights influenced by it. Reusing an augmented checkpoint or optimizer state does not produce a clean Setting A comparison.

Canonicalize excluded identities before filtering, including aliases, isoforms, gene families, complexes and multi-target interventions. Resolve ambiguous identities explicitly. Perform exclusions before normalization or feature selection learned across intervention responses. Freeze the resulting source manifest and split hashes before TUNE selection.

## K562 context and evidence quality

Use baseline cell-state measurements and independent molecular annotations. For each route retain species, cell line/subclone, compartment, assay condition, dose and timing where applicable. RNA expression is an availability clue; it does not measure protein activity. Missing expression in sparse single-cell controls is weak evidence for absence.

Strong genetic incompatibility or an impossible compartmental assignment can exclude a route when supported. Incomplete expression, missing assay coverage and cross-cell-line evidence ordinarily call for uncertainty or downweighting. Avoid deleting poorly studied genes simply because their annotations are sparse.

Use the existing validated `GeneCatalog` and persisted perturbation identity map as the authority for every target identity, retaining reviewed historical-ID exceptions. External sources join by stable accessions into that HGNC identity space; transcript accessions require an archived transcript-to-gene parent map. Do not substitute transcript IDs into gene fields or add source-specific display-name fallback rules. Extend the same catalog schema for intermediate genes without changing target records. Maintain UniProt/isoform mappings and pinned genome/transcript versions. Preserve reaction entities and noncoding/metabolite identifiers. Apply genome-build conversion to peaks explicitly, retaining unmapped and multiply mapped records. K562 copy-number and rearrangement context can affect interpretation of reference-genome loci.

Deduplicate by original experiment/assertion, not by database name. ENCODE→POSTAR/ReMap, SIGNOR/PSP→OmniPath, and TRRUST/DoRothEA→CollecTRI can represent repeated access to the same evidence. Confidence should reflect independent support, context and assay quality.

## Coverage and evaluation acceptance criteria

Before training, produce a row for **every** FIT/TUNE/HOLD perturbation with canonical mapping, activity memberships, candidate paths, evidence class, unresolved steps, context conflicts and the reason for any remaining gap. Report incremental source coverage and overlap rather than summing overlapping counts.

Track five distinct levels:

1. Gene successfully mapped.
2. Supported assignment to a molecular process.
3. A complete curated or binding-supported candidate route to a measured output.
4. A route whose missing terminal effects are learned from FIT.
5. A numerically usable contribution during the forward and backward pass.

A large membership graph can satisfy level 2 while failing levels 3–5. Adding an unconstrained learned output to every process cannot be reported as complete biological coverage.

For each process, report the number and diversity of FIT interventions informing its effects. Mark held-out genes that depend on activities with no FIT support. Use fixed, biologically justified parent-process sharing where necessary, while retaining the uncertainty of an unsupported fine-grained activity.

The real-versus-shuffled comparison must use the same covered intervention set, supported output set, input scale and missingness pattern. Preserve relation type, context stratum, sign distribution and relevant source/target degrees where feasible, and explicitly verify reachability. Report unchanged-edge fraction. If a null fails those conditions, redesign it or restrict the comparison to a fixed common support and report the full-set result separately.

Measure response change correlation together with an amplitude-sensitive error metric, and break down results by mechanism class, perturbation strength and external-data coverage. Give the heterogeneous baseline and a simple linear/transfer baseline the same permitted inputs. In Setting B, include direct external-profile transfer where possible.

TUNE selects models and hyperparameters. The existing config already labels HOLD as development evidence; final paper confirmation needs untouched evaluation data or a newly locked split. Annotations and identities may be inspected for coverage without fitting to response outcomes.

## First-principles comparison and implementation order

A useful source must help complete intervention → activity change → downstream effect → measured expression. Membership, path existence, causal interpretation and learnability are separate criteria. The actual bottleneck is dominated by missing machinery routes: 942 disconnected FIT genes have no outgoing relation, and 537 already have a complex assignment. This supports a coordinated reaction/process representation and targeted downstream mechanisms.

The ordering below assesses both proposed catalogues. It is not a measurement of source-by-source incremental coverage.

| Candidate | Fit to the current problem | Decision |
|---|---|---|
| **Reactome reactions + explicit Complex Portal/CORUM entities** | Broadly connect components to specific activities while repairing flattened complex/set semantics. Existing Reactome pathway membership covers 1,684/2,057 identities in the archived source inventory; that does not establish reaction coverage. Existing CORUM membership alone leaves 537 FIT interventions disconnected. | Build together as the core representation. Reuse membership assets, add reaction/function semantics, and require a downstream or FIT-learned output route. |
| **RNA processing and mitochondrial process routes** | Directly target major observed gaps: spliceosomes, ribosomes, mitochondrial ribosomes and assembly machinery. MitoCarta adds process specificity; eCLIP adds candidate RNA targets; selected stress mechanisms connect activity disruption to regulators. | First additions alongside the core. They should not wait behind a broad TF-element refinement campaign. |
| **GO-CAM** | Particularly suitable causal predicates and activity instances, with limited breadth. The user-supplied archived count is 261/2,057; the local parity receipt confirms the 2,057-row artifact, while the numerator was not recomputed here. | Reuse and parse as a targeted supplement where it completes a route. Its available coverage cannot support making it the universal missing-mechanism solution. |
| **Acquired CollecTRI/DoRothEA** | Essential terminal transcriptional links, already acquired. More TF targets alone cannot give a ribosomal or spliceosomal perturbation an upstream activity route. | Audit retention, identifiers, complexes and reachable outputs now; use existing assets in the core. Reacquisition is conditional on a specific missing link. |
| **Controlled local OmniPath Metabo import** | Allosteric, receptor and transporter relations can connect metabolic states to activity mechanisms that reaction membership alone lacks. | Acquire these layers now with full records and pinned local construction; quantify routes beyond Reactome. Evaluate enzyme–reaction–metabolite overlap separately. |
| **Functional PTMs, ubiquitin substrates, metabolism and transport** | Address verified additional gene classes, including PP1 regulatory subunits and trafficking/metabolic examples. Breadth and source reliability vary. | Add when the per-gene gap ledger identifies the corresponding missing step. Use functional evidence and reaction context. |
| **ABC/SCREEN → measured ENCODE → motifs → rE2G/AlphaGenome** | Refine regulatory-element routes. The existing 1,176 disconnected FIT genes with AG context show that context availability alone has not supplied their source mechanisms. | Conditional refinement in this approximate acquisition order; change it for a demonstrated bottleneck or already available stronger evidence. |
| **PPI/STRING, GO/RNA memberships, domains, localization, Hallmark, RaMP** | Useful background and grouping. Several sources are already present or archived; high coverage alone does not establish direction or new information. | Supporting features with a specific hypothesis and source deduplication. Existing membership reuse can assist the core without adding another generic descriptor. |
| **External functional responses** | Can measure unknown links, but change the information available for prediction and may cover few relevant identities. | Separate A/B construction after filtering, with same-information simple baselines. |

**Practical first build:** use a small set of process states covering mitochondrial translation/import, ribosome assembly/translation, splicing/surveillance/export, chromatin/transcription, and nuclear transport. For each, combine existing membership with available reaction or causal evidence and a clearly labeled FIT-learned map for unknown effects. The 12 mechanism classes above remain the coverage checklist; unresolved mechanisms remain explicit.

**Identifiability matters:** a shared process response is most learnable when FIT contains several informative component perturbations, with held-out components entering through independent biological assignments. MED9 in FIT, MED10 in TUNE and MED20 in HOLD illustrate the intended structure. Their effects need not be interchangeable. A process with no relevant FIT support and no downstream prior remains poorly constrained regardless of database size.

The minimum evidence of progress is newly usable, traceable activity-to-output routes for actual missing interventions, together with a measurable bounded model contribution. Neither catalogue guarantees a causal answer for every gene. Revise the order after measuring marginal coverage, without consulting held-out response outcomes.

**Source refinements from the added list:** retain [Hallmark](https://www.gsea-msigdb.org/gsea/msigdb/collections.jsp) as source-audited supporting gene sets, [RaMP](https://github.com/ncats/RaMP-DB) as pathway/chemical annotation support, and raw [UniProt PTM records](../../../../archive/evidence/k562/prior_inventory/source_sets/ptm_uniprot.json) as site/state evidence attached to functional reactions. [ENCODE-rE2G](https://github.com/EngreitzLab/ENCODE_rE2G) is trained on enhancer perturbation screens; its predicted links and training provenance require explicit labels.

## GPU implementation and short experiments

Build immutable sparse memberships and typed relation operators once. Transfer them and static decoder/readout constants to the GPU once. Batch intervention propagation and relation operations with sparse multiplication/scatter operations. Keep Python parsing, string mapping and sample filtering outside the forward pass. Use chunking when necessary, with resident graph operators. Do not prematurely force all source evidence into a fixed 32-dimensional representation; retain sparse source identity and assess any later compression.

Replace the silent zero-initialized contribution with a small, measurable initialization calibrated from FIT feature statistics. Bound the relevant mixing/projection scales during joint training, and log actual activation scales and signed loss pressure alongside gradients. This is a proposed optimization control; it does not establish that a prior is useful.

A short smoke comparison should establish nonzero bounded activity contributions, stable gradients, identical eligible information, and matched null coverage. Follow the existing short-sprint runtime constraint. Another long run of a silent branch would not resolve the current uncertainty.

The [first process-layer build and canonical-identity audit](PROCESS_ACTIVITY_BUILD.md) are now complete. Settings A/B coincide for its curated/baseline sources; external response imports remain pending. It measures process assignments and candidate RNA routes separately and passes a vectorized L4 incidence check. Predictor integration, cell-context refinement and accuracy comparisons remain subsequent steps.
