# Unified student biological graph: width 176 versus 64

Seed 123464, paired against the promoted CORUM-removed baseline (TUNE 0.664603656, HOLD 0.621092629). Both arms use the same prepared graph and frozen source records. Fresh model/teacher initialization; unchanged teacher/control, decoder, losses, schedule and TUNE stopping. No minimum training passes; ceiling 32. HOLD is opened after checkpoint selection.

## Inputs and construction

2,057 gene nodes, 5,738 existing regulatory-region nodes, and 6,757 annotation nodes: 676 HGNC groups keyed by stable group ID, 1,279 GO MF, 3,372 GO BP, 977 GO CC, and 453 UniProt keyword nodes. HGNC memberships come from frozen HGNC complete-set records; direct GO and keyword memberships come from frozen UniProt rows. All available memberships are rebuilt without the historical per-gene 128-feature cap. No superclass features, identity hashes or ontology ancestor expansion.

The historical mixed gene-family matrix contained 9 superclass flags, 676 HGNC groups, 2,048 hashes, 973 GO CC, 1,279 GO MF, 3,372 GO BP and 453 keywords. The separate GO matrix contained all 5,628 terms; its four extra CC terms are restored here. Both historical compressed student blocks are removed. Their historical removal experiments therefore did not isolate HGNC alone.

The Interaction112 source matrix is six weighted 2,057-by-2,057 adjacency blocks plus 18 attributes, not an external-partner matrix. Preserve source-specific weighted edges for BioGRID, IntAct, HuRI, APID, Complex Portal and ComPPI; remove self-edges and divide incoming weights by max(1, destination weight sum) within each relation. This leaves weak ComPPI evidence attenuated for 25 of its 1,090 destination genes (minimum resulting row sum 0.77); other nonempty relation rows sum to one. There are 93,579 unique undirected endpoint pairs across sources. Preserve 18 attributes (six source-presence, six log-degree, six localization), standardized on FIT genes only. GenePT64 remains a fixed gene input. No per-gene learned ID embedding.

## Computation and shapes

The existing ResponseContextEncoder owns a biological propagation module and the existing masked response channel. The biological graph has 14,552 nodes and 27 relations: ten bidirectional annotation membership relations, six PPI sources, and eleven existing non-interaction regulatory/region relation types. Three synchronous typed residual updates operate at width d throughout, d=176 or 64. Gene initialization is Linear(64,d)(GenePT) + Linear(18,d)(PPI attributes) + shared gene-type vector. Regions use Linear(64,d) of existing outcome-free region encodings; annotation terms have learned d-vectors. Each typed update averages normalized incoming relation messages, applies SiLU and a residual LayerNorm.

The resulting gene state Z has shape [2057,d]. Gather Z_query [batch,d] and Z_fit [1703,d]. Linear(d,256)(Z_query) is added to Linear(64,256)(masked response context), followed by the unchanged student nonlinear layers and projection to query128. Retrieval compares [query128,Z_query] against [teacher_key128,Z_fit] through a (128+d)-square metric: 304-square for d176, 192-square for d64. There is no appended Interaction112 and no Family/PPI balancing parameter.

The same Z is projected d-to-64 into response-graph gene seeds once per forward context. The existing query/hidden-donor masking, regulatory nodes and eleven non-interaction channels remain. Its old interaction channel is disabled to avoid a second PPI path. Annotation nodes belong to the shared outcome-free biological graph; they are not appended to query-specific response packs. Shared annotation hubs never ingest perturbation responses. Response proxy similarities are rebuilt from fixed, normalized consolidated annotation memberships, not supervised Family64. Noise scale derives from detached FIT Z. Teacher/control still retain baseline inputs; this experiment makes no claim to remove those inputs from the teacher.

## Execution and verification

One L4 per width. A bounded full-data CUDA gate must pass before training: legacy-input poison invariance, hidden-response poison invariance, full 128-query backward, live annotation/PPI/regulatory gradients, optimizer coverage, fixed decoder basis, and exact strict checkpoint reload. Explicit implementation self-review is in UNIFIED_GRAPH_CODE_REVIEW.md.

Every pass prints TUNE, best TUNE, baseline delta and elapsed time. Selected TUNE and HOLD are saved and printed before ViperCloud construction or publication. Cloud transfer detail goes to upload.log. Immutable prepared inputs, selected model, snapshot, predictions, reports and cloud receipts are preserved after scoring. Native VIPER stage verification and independent confirmation are not claimed.
