# First process-activity build — 30 September 2026

The first layer now contains Reactome v97 reaction roles, the existing pinned CORUM memberships, and MitoCarta3.0 process assignments. It substantially improves intervention-to-process coverage. Most process-to-expression effects remain unknown and need FIT learning; the build does not label membership as a complete causal mechanism.

## Coverage of previously disconnected perturbations

| Status | FIT | TUNE | HOLD |
|---|---:|---:|---:|
| Previously disconnected | 1,241 | 57 | 213 |
| Now have a process/complex assignment | **984** | **52** | **187** |
| Have a Reactome catalyst/regulator-complex assignment | 771 | 50 | 161 |
| Share a process with at least 2 other FIT perturbations | **850** | **49** | **174** |
| Share a process with at least 5 other FIT perturbations | 771 | 48 | 164 |
| Share a process with at least 10 other FIT perturbations | 667 | 47 | 149 |
| Gain a candidate direct route to an explicitly identified RNA product | 17 | 1 | 4 |
| Still lack a process assignment | 257 | 5 | 26 |

The preceding connectivity graph had candidate routes for 462 / 25 / 59 perturbations. The rows above evaluate its disconnected subset. The new process-assignment counts are a different endpoint and must not be added to the old route counts and advertised as established causal coverage. They measure opportunities to learn shared effects.

The support calculation excludes the query itself when it is in FIT, and never counts TUNE or HOLD responses as training support. Raising the threshold from two to ten other FIT members retains 149 of the 174 newly supported HOLD genes, so the broad improvement is not driven only by pairs of annotated genes. Shared support does not establish that all subunits have the same effect.

Source coverage overlaps: Reactome assigns 941 / 51 / 181 of the disconnected genes; CORUM assigns 537 / 41 / 121; MitoCarta assigns 173 / 10 / 34. These counts are not additive, and overlap is retained explicitly.

## What the assignments mean

- **EXOSC8 (TUNE):** a component of the catalyst complex for exosome-mediated RNA digestion, sharing that process with FIT genes including EXOSC1, EXOSC3, EXOSC4, EXOSC6 and DIS3. The generic RNA-substrate annotation does not specify every affected transcript.
- **TRMT10C (HOLD):** participates in mitochondrial tRNA modification and RNase-P processing. Its tRNA-methylation activity has other FIT members PRORP and HSD17B10. Reactome also provides explicit mitochondrial transcript-processing products.
- **MRPS14/MRPL18 (HOLD):** mitochondrial ribosome activities now have substantial FIT support. Their downstream stress-response engagement is still an unknown coupling; no universal mitochondrial-gene-to-ATF4 edge was invented.
- **ALYREF (TUNE):** receives explicit RNA-export machinery assignments. These preserve its role in the machinery rather than implying that its knockout copies another regulator's expression response.

The five remaining unassigned TUNE identities are TREX2, NIFK, TANGO6, NVL and DHX33. HOLD gaps include TSR2, MDN1, RPF1, KRI1, RBM19 and PPP1R11. The full ledger identifies the missing step for every perturbation.

The import contains over 13,000 reaction activities. They must not become thousands of independent, unconstrained expression programs: many have identical FIT membership patterns, and many have no FIT member. Their topology and annotation can remain distinct while unsupported output parameters share statistical structure. The subsequent [joint process-activity integration](JOINT_PROCESS_ACTIVITY.md) implements this sharing, bounded scale and a coverage-matched control, and reports the completed short training comparison.

## Canonical identifiers

The initial compiler used the pinned HGNC snapshot but omitted the project's authoritative catalog gate. This was corrected before finalization.

- Load the existing validated `GeneCatalog`, SHA `5b7aa2c922f5bb46eceb9dafc02621d0c4170b1f2dc16d0ad5c57a62dd4786c2`.
- Load the persisted perturbation identity map, SHA `4f463824e3c71637a763d497e736622cd1760464742712f93858118c3020319c`.
- Require all **2,057** current perturbation identities to match those artifacts exactly; preserve their historical-ID exceptions and target records.
- Use the existing shared HGNC symbol-resolution implementation for source gene labels such as MitoCarta symbols.
- Map RNA through archived **ENST → parent ENSG → HGNC** accessions. The Ensembl release-116 lookup returned 163 of 173 queried stable transcript accessions. Unresolved accessions remain unmapped. No RNA display-name fallback remains enabled.
- Preserve original and returned transcript versions. The lookup establishes parent identity, not sequence or coordinate equivalence across transcript versions.
- Extend the same `GeneCatalog` schema for intermediate genes, without changing target records. Ambiguous secondary accessions remain explicitly unknown. Source transcript labels remain source annotations and cannot enter the Ensembl gene field.

The name-based intermediate build is superseded. The final accession-based build retains the reported intervention coverage and candidate RNA-route counts. Source-record mappings, extended catalog and all input hashes are saved.

## Semantics, context and split limits

The graph distinguishes complex components, entity-set members, catalytic active units, controllers, reaction inputs/outputs and reversible reactions. Modified entities, locations, component stoichiometry, source cross-references and comments remain in the archived BioPAX records. No equal-member complex weighting is imposed. Unknown signs have an explicit mask; a positive catalytic effect on reaction rate is not relabeled as a positive expression effect.

The active process assignments exclude 2,177 disease-pathway reactions and 200 TP53-involved reactions as a conservative initial K562 filter. Full raw assertions are retained separately. Expression, compartment feasibility and other cell-context filters are still pending; generic human mechanisms can be inapplicable to K562. In particular, the explicit RNA-route count includes transcription and RNA-processing candidates whose net abundance effect and context are not yet validated.

No target response arrays were opened, and no external perturbation profiles were imported. Settings A and B are therefore identical for this layer. This does not certify inherited inputs such as the existing functional DepMap branch for the strict information setting; that remains a separate provenance task. Current Family64 remains Joung-free.

No model was trained during this source-build stage. The tests cover complex versus alternative-set semantics, conversion direction, unknown signs, self-exclusion from FIT support and cyclic pathway traversal. The artifact verifier checks hashes, index bounds, split support and canonical identity preservation. Its L4 smoke test keeps numeric graph arrays resident and verifies vectorized incidence aggregation. Training and prediction-readout checks were subsequently completed and are documented separately in [JOINT_PROCESS_ACTIVITY.md](JOINT_PROCESS_ACTIVITY.md); they establish integration, with no demonstrated generalization advantage yet.

## Pending sources and Metabo decision

Complex Portal bulk access timed out; the first layer uses the verified CORUM archive and Reactome complex structure. GO-CAM activities, K562 eCLIP target edges, curated machinery-to-stress bridges and external-response layers remain pending. The registry distinguishes completed imports from these planned additions.

**OmniPath Metabo is included in acquisition and evaluation now.** The documented local builders and full-column export support an immutable, source-resolved import even when the hosted preview is unstable. Start with allosteric, receptor and transporter relations, then assess enzyme–reaction–metabolite overlap with Reactome. Preserve native assertions and compartment/chemical identities. Substrate/product participation, binding, transport and activation/inhibition must remain different relation types; a flattened `mor`/sign field is insufficient evidence of a causal activity effect.

Archive implementation/dependency versions, configuration, full upstream records and checksums. Measure added mechanisms and routes among the remaining disconnected genes, deduplicate common primary sources, and compare incremental contribution with matched layer ablations and coverage-matched nulls. No Metabo records were imported in this pass. See the [source registry](../../../../archive/reports/direct_mil_gap/regulatory_priors/source_registry.json) and [updated specification](REGULATORY_PRIOR_SPEC.md).

## Artifacts and reproduction

- [Per-perturbation ledger](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_v1/coverage_ledger.tsv)
- [Full witnesses](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_v1/coverage_ledger.json)
- [Build receipt](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_v1/graph_receipt.json)
- [Validation](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_v1/validation.json)
- [Canonical catalog extension](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_v1/gene_catalog_extended.json)
- [Numeric graph](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_v1/process_activity_graph.npz)
- [Additional coverage analysis](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_v1/coverage_analysis.json)

Scripts are `tools/fetch_process_activity_sources.py`, `tools/fetch_reactome_transcript_mapping.py`, `tools/build_process_activity_graph.py`, and `tools/verify_process_activity_graph.py`. Run from this checkout with `PYTHONPATH=src` and the project's Python environment. The canonical HGNC/catalog/map and existing graph inputs are pinned in the builder. Fetch the pinned Reactome/MitoCarta files into `OUT/raw`, restore the archived Ensembl transcript-map JSON and receipt there, build with `--base EXISTING_CONNECTIVITY --out OUT`, then verify with `--out OUT --cuda`. The transcript lookup acquisition script is available for explicitly preparing a new archived crosswalk; later live responses must not silently replace this build's pinned mapping.

The full remote build is under `/home/machina/rico-controlstate-stopping-experiment/regulatory_activity_pilot/20260930_process`. Repository artifacts retain the compiled graph, source-record archive, mapping, receipts and ledger; the 174 MB raw Reactome archive is reproducibly fetchable from its pinned v97 URL.
