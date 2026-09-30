# Mechanistic heterograph: downstream routes and full training

The model now connects perturbations to explicit activity states and then to
individual expression outputs. It retains the reviewed AG TF–region–gene graph,
its encoders and gates, the heterogeneous response backbone, and the acquired
OmniPath signaling graph. RNA-processing outputs have their own target routes;
they do not have to travel through a TF-binding edge.

**Training is in progress. No full-run accuracy conclusion is available yet.**
The execution is pinned to
[27a90159](https://github.com/pvd232/rico-rebuild/commit/27a90159fa32b42e85ad4c12ce10be16ed6df5cf),
[GitHub Actions run 36709201877](https://github.com/pvd232/rico-rebuild/actions/runs/36709201877).

## What the new paths mean

An intervention creates changes in its protein activity and in the biological
operations it supports. The existing process compiler retains catalyst,
activator, inhibitor, input-component and membership roles. Its intervention
logic distinguishes required components from alternative members. Downstream
reaction dependencies preserve product/input/controller semantics. The new
runtime retains explicit complex nodes, and uses a required-component capacity
minimum for the inherited OmniPath complexes. This last assumption is a model
of required membership, not a claim that every annotated subunit is equally
essential in K562.

The activity graph includes 69,102 directed signed OmniPath links, 27,737
product-to-process dependencies, and 2,881 mapped GO-CAM causal links. GO-CAM
activity instances are retained rather than collapsed into GO co-annotation.
Projection from a specific activity or protein product to a generic protein
activity is explicitly an unknown learned translation. Modification and
compartment details remain in source records; they are not a complete dynamic
model of every molecular state.

The mitochondrial candidate route goes from loss of mitochondrial machinery to
an uncertain stress-engagement step, then OMA1 activity, cleaved cytosolic DELE1,
HRI activity, eIF2α phosphorylation and selective ATF4 translation. The cytosolic
ribosome route has a separate, uncertain collision-engagement step, with ZAKα
and GCN2 branches. Reduced translation is not hard-coded to equal a collision.
Direct knockdown of a required stress-chain protein disables that protein's
explicit active-state instance. Generic human signaling remains a prior;
whether an intervention engages it in K562 must be learned.

For RNA processing, 145 released baseline K562 eCLIP experiments provide 139
canonically mapped RBPs and 137,010 RBP–RNA candidate pairs across the catalog.
Peaks are replicated GRCh38 IDR calls, mapped strand-specifically onto GENCODE
29 gene bodies. Overlapping genes remain explicit ambiguity, not silently
resolved aliases. Within the 5,000 measured output genes, the runtime uses
74,083 direct RBP–RNA pairs and 54,115 candidate process–RNA target pairs. The
latter require a catalytic RNA-processing assignment and a binding witness.
There are also 49 explicit Reactome RNA-product output links. None of these
binding edges supplies a measured response sign or magnitude.

The two curated stress-chain sources are
[Guo et al., Nature 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7147832/) and
[Wu et al., Cell 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7384957/).
The RNA-binding resource is
[Van Nostrand et al., Nature 2020](https://www.nature.com/articles/s41586-020-2077-3),
with current selected ENCODE accessions and raw-file hashes in the source receipt.
GO-CAM comes from the official pathway-like human model archive, not the old
compressed GO-CAM descriptor. Every newly mapped gene goes through the persisted
canonical catalog and HGNC snapshot. The inherited 67 unresolved Ensembl
placeholders remain unresolved and receive no new external identifier joins.

## How it predicts and learns

Twelve bounded directed activity updates produce target-specific transcription
and RNA-processing channels. Existing curated TF targets and AG-derived target
links remain the transcriptional terminal maps. The original AG region graph
also remains active in the heterogeneous backbone. Expression outputs never
feed back as though measured RNA changes were protein activity.

A shared nonlinear gene readout combines the backbone's retrieved expression
with these mechanistic channels. It is initialized to replay the backbone when
activity is absent. The entire backbone and the new activity/readout parameters
optimize the same FIT prediction loss; no frozen-backbone error target is fitted.
Unknown signs and strengths are learnable. Process source parameters share the
existing FIT-supported groups; unsupported processes use their learned mean
rather than receiving an arbitrary larger gain. Calibration uses FIT queries
only. State propagation, channel norms, input strength and both readout
projection changes are bounded.

The typed activity edges execute as one batched CUDA gather/scatter per update.
The unchanged sparse implementation is retained as a numerical reference.
Topology, evidence, activity states, masks and learned parameters remain on the
GPU during computation. Full training uses GPU activation recomputation for the
activity minibatches to bound memory. This is not CPU offload. The objective
retains full-FIT reconstruction and teacher alignment weight 1; the gene loss
uses the actual evaluated readout. Alignment directly supervises the shared
backbone query, while the target-specific activity channels receive the gene
prediction loss. Signed loss pressures and actual gain updates are recorded.

## Scope of coverage and controls

At depth 12, the compiled candidate graph reaches expression from 1,039/1,703
FIT, 62/82 TUNE and 192/272 HOLD perturbations. This includes uncertain learned
bridges and is a structural reachability count, not proof of a measured causal
effect. It is not directly comparable to the earlier shallower reachability
counts. The remaining interventions still have the heterogeneous predictor,
but lack a complete candidate terminal route in this activity graph.

The full experiment continues all three arms from the same reviewed checkpoint
and Adam state, for a fixed 16 epochs and 224 updates per arm. Every FIT example
appears once per epoch. The arms are AG continuation, real mechanistic targets,
and shuffled terminal targets. They use the same FIT order, withheld-donor masks,
noise seed, learning-rate schedule, fixed calibration queries and prediction
objective. The final epoch is fixed in advance.

The target permutation preserves each query's channel coverage, norm and
cross-channel target pattern, while changing which output genes receive it.
It does not preserve every individual output gene's incoming degree. The
shuffled arm has the same added readout capacity as the real arm; the plain AG
continuation does not. Reported FIT PD uses a fixed 128-query monitor, while
training losses aggregate all 1,703 FIT examples. TUNE and HOLD are evaluated
without updates. HOLD is development evidence in this repeatedly inspected
project, not a fresh final paper test.

No external knockdown response profiles or response-derived footprints were
imported. Baseline binding and curated statements may involve TUNE/HOLD gene
identities under both agreed settings. The pre-existing DepMap lineage audit
remains separate; this acquisition does not certify every inherited input.
Current Family64 is unchanged and Joung-free.

## Debugging receipts

- [36708274482](https://github.com/pvd232/rico-rebuild/actions/runs/36708274482)
  stopped on inherited unresolved output identifiers. They are now retained as
  unresolved placeholders, without invented biological mappings.
- [36708499882](https://github.com/pvd232/rico-rebuild/actions/runs/36708499882)
  compiled the graph and verified route cuts, then stopped on nonfinite
  gradients. A zero channel's RMS normalization had an undefined derivative.
  The denominator now has a finite floor, with a disconnected-channel test.
- [36708853349](https://github.com/pvd232/rico-rebuild/actions/runs/36708853349)
  passed all three integration arms in 42.38 seconds with finite gradients and
  active AG/activity branches. It was cancelled before completing full training
  so the full experiment could use the vectorized activity kernel. It is not an
  accuracy result from 16 epochs.

The calibrated route-cut checks in that passed gate changed expression by
0.317% of FIT response RMS for MRPL18, 0.777% for RPL31, and 0.208% for U2AF1 in
the isolated readout test. This establishes measurable information flow, not the
correct biological magnitude. Model-level disabling and matched training are
needed to assess usefulness.

## Remaining biological limitations

The graph is not a complete causal model of K562. Stress engagement and several
state translations are learned hypotheses. Generic human priors still require
broader expression/compartment feasibility filtering beyond the existing
Reactome disease/TP53 exclusions and K562 eCLIP context. eCLIP is represented at
gene level; the original coordinates remain available, but isoform-specific
splicing is not modeled. Complex Portal recovery, typed Metabo import and other
stress/process routes remain incomplete. The full-run result must decide whether
these implemented routes help; topology and nonzero gradients cannot decide it.
