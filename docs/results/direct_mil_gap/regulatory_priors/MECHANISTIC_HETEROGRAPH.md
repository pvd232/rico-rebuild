# Mechanistic heterograph: downstream routes and full training

**Latest follow-up:** the missing bound on the original AG maps has now been
implemented, debugged and tested in another full matched experiment. It modestly
improves HOLD but does not resolve overfitting or establish a benefit from correct
mechanism evidence. See [the final correction report](MECHANISTIC_GAIN_CORRECTION.md).
The report below preserves the first, unconstrained experiment.

The model now connects perturbations to explicit activity states and then to
individual expression outputs. It retains the reviewed AG TF–region–gene graph,
its encoders and gates, the heterogeneous response backbone, and the acquired
OmniPath signaling graph. RNA-processing outputs have their own target routes;
they do not have to travel through a TF-binding edge.

**Full training and checkpoint diagnostics completed. The implementation runs,
but the predictive result is negative.** Correctly assigned mechanism targets
do not outperform the matched shuffled targets on both splits, and all three
continuations trail the previous successful heterogeneous checkpoint. More
structural coverage has not established useful biological generalization.

The training execution is pinned to
[27a90159](https://github.com/pvd232/rico-rebuild/commit/27a90159fa32b42e85ad4c12ce10be16ed6df5cf),
[GitHub Actions run 36709201877](https://github.com/pvd232/rico-rebuild/actions/runs/36709201877).
The final checkpoint diagnostics ran at
[5b136727](https://github.com/pvd232/rico-rebuild/commit/5b13672723b2c4b6fe61c201e98b3403f3f99b15),
[run 36712795216](https://github.com/pvd232/rico-rebuild/actions/runs/36712795216).
Both Actions runs succeeded. Exact model hashes, artifact digests and replay
instructions are in the [GitHub receipt](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/github_receipt.json).

## Full training result

These are **16 additional epochs from the reviewed epoch-16 AG checkpoint**,
not fresh training from initialization. Each arm completed 224 updates, seeing
all 1,703 FIT perturbations each epoch. Initialization, saved Adam state,
training order and donor-hiding streams were matched. The streams have identical
SHA-256 receipts. The backbone and new parameters were optimized jointly.

| Fixed checkpoint | TUNE | HOLD |
| --- | ---: | ---: |
| Previous successful heterogeneous model (historical reference) | 0.662508 | 0.618853 |
| Starting reviewed AG model | 0.662340 | 0.618188 |
| Continued AG control, epoch 16 | 0.661011 | 0.615846 |
| Real mechanism targets, epoch 16 | 0.660887 | 0.615511 |
| Matched shuffled targets, epoch 16 | 0.660811 | 0.615561 |

The historical heterogeneous model was not retrained in this run; the matched
continued control contains the same reviewed AG backbone as the activity arms.
The real arm is 0.000335 below that control on HOLD and 0.000050 below the
shuffled arm. These small real-versus-shuffled differences do not establish a
benefit from biological assignment. The paired target-bootstrap HOLD interval
for real minus shuffled is [-0.000160, 0.000051]. This is a descriptive
single-seed comparison; the bootstrap assumes exchangeable perturbations and
does not account for training seeds or study selection.

![Fixed-run learning curves](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/training_curves.png)

FIT prediction improves as held-out performance declines in all three arms.
The real and shuffled learning curves almost overlap. Resetting the learning
rate and continuing an already trained backbone is part of this protocol; the
result does not show that every possible training schedule would fail. No
checkpoint was selected using these curves: epoch 16 was fixed in advance.

The three training arms took 35.75 minutes in total. The vectorized GPU
integration gate took 40.15 seconds, and final diagnostics took 35.36 seconds.
No steps clipped gradients or encountered nonfinite values. All saved final
checkpoints replayed their scores within the required 3e-7 tolerance. These
checks establish execution correctness, not prediction superiority.

## What the final diagnostics actually establish

**The inherited AG amplification problem persists.** The two original evidence
value maps were not bounded by the constraints on the newly added readout.
Their combined spectral gain increased from 8.83256 to 14.58204 in the real arm,
about 65%. The continued control and shuffled arm ended at essentially the same
gain. Disabling the four original AG backbone relations changes HOLD from
0.615511 to 0.617362, but reduces TUNE from 0.660887 to 0.660605. This implicates
the retained AG message path in the HOLD degradation; it does not establish a
uniform improvement from removing AG. This intervention retains AG-derived
activity terminal targets, so it is not an ablation of all AG information.

**Most of the added readout's learning is independent of mechanism input.**
Disabling all new activity changes HOLD by only +0.000006 and FIT monitor PD by
-0.000079. Replacing the entire shared readout with its original identity
function changes HOLD by +0.000166 and FIT PD by -0.001731. Its HOLD prediction
RMS change is 0.013080, versus 0.000301 for disabling mechanism input, a factor
of 43.5. The shared readout can warp the base prediction even when activity is
zero, and both projection-deviation constraints reach their 0.1 limits. This
is evidence for an easy general FIT-fitting path that dominates the contribution
of the new biological inputs. It is not evidence that the acquired priors have
no predictive information.

**The unknown effects are mathematically learnable but poorly learned here.**
New activity gradients are finite and nonzero, but no unsigned terminal
coefficient crosses its positive 0.2 initialization during this run. The readout
gain moves only from 0.040000 to 0.040203. The contractive propagation and
13-channel averaging keep contributions small. GO-CAM route removal changes
HOLD prediction RMS by only 1.32e-7, despite adding structural routes. This
distinguishes reachability from usable signal. A gradient-existence check alone
was insufficient to establish learnability within the training budget.

**The route effects are small and mixed.** Removing RNA targets reduces TUNE by
0.000012 and HOLD by 0.000009; removing stress engagement improves them by
0.000003 and 0.000002. Removing OmniPath signaling reduces TUNE by 0.000022 and
improves HOLD by 0.000004. These are local saved-checkpoint interventions, not
independent retraining experiments or validation of causal biological effects.
Every intervention, including per-perturbation changes and covered/uncovered
groups, is preserved in [the diagnostic receipt](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/diagnostics.json).

Teacher alignment remains weight 1. Its recorded direct gradients into the new
activity coefficients and readout gain are absent; the gene prediction loss
supplies those gradients. Teacher alignment still affects the shared backbone.
This run does not separately identify which backbone loss caused the legacy
gain growth, and it should not be described as proof that distillation caused
the new branch to fail.

## Consequence for the next correction

Do not add more sources or lengthen this unchanged continuation as the immediate
response. The next correction must address the observed optimization routes:
bound the original AG value projections during training as well as the new
readout; remove or explicitly match the new readout's ability to improve FIT
without biological input; and verify that unknown signs can be learned from FIT
within the allotted update budget. Keep the full AG graph and joint objective.
The relevant gate is useful target-specific learning relative to a matched null,
not merely nonzero gradients or a larger coverage count. These corrections have
**not** been run in the reported experiment. No predictive-success claim is made.

## Receipts and saved models

- [Full training log and metrics](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/full_training.json),
  [paired comparison](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/comparison_summary.json),
  [per-perturbation scores](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/full_per_perturbation_scores.npz).
- [Saved-checkpoint diagnostics](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/diagnostics.json) and
  [intervention scores](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/diagnostic_scores.npz).
- [Training artifact: all final models and optimizer states](https://github.com/pvd232/rico-rebuild/actions/runs/36709201877/artifacts/11095202314).
- [Diagnostic artifact](https://github.com/pvd232/rico-rebuild/actions/runs/36712795216/artifacts/11094677872).
- [Hashes, exact arm modes and GitHub execution receipts](../../../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/github_receipt.json).

The Actions model artifacts expire on 2026-10-30 under the configured 30-day
retention. Source evidence, compiled graph, metrics, curves and hashes are also
checked into this branch. Replay must restore the target-shuffle flag from the
receipt; that Python mode flag is not a tensor in the checkpoint state dictionary.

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
only. State propagation, channel norms, input strength and both new readout
projection changes are bounded. The original AG evidence value projections are
not constrained in this experiment; the measured consequence is documented above.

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
effect. At the same depth, the inherited signaling/TF routes reach 476 FIT,
27 TUNE and 63 HOLD perturbations, so the new candidate routes add 563, 35 and
129 respectively. These counts are not directly comparable to the earlier
shallower reachability counts. The remaining interventions still have the heterogeneous predictor,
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
stress/process routes remain incomplete. The full-run result has not demonstrated
that these implemented routes improve prediction. Topology and nonzero gradients
cannot substitute for that missing result.
