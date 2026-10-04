# Broader AG coverage and joint activity integration — 2026-09-30

The earlier 48/1,703 figure counted FIT perturbations whose encoded protein had
an AG binding track in the restricted directional screen. It was an inadequate
description of the available AG evidence. The recovered context export contains
18,455 gene identities, with usable profiles for 16,358 genes, including 1,623 of
the current 1,703 FIT perturbations and 4,922 of the 5,000 measured output genes.

The user explicitly rejected frozen-backbone residual correction. The residual
pilot is marked `rejected_design` in `rejected_residual_pilot.json`, its training
script was removed, and its scores are excluded from architectural conclusions.
The replacement puts activity features inside the jointly trained predictor.

## Coverage expansion

The builder now permits intermediate regulators and output genes outside the
2,057 perturbation identities. Archived track names are joined to the pinned
protein mapping by verified normalized names; channel positions are not assumed
to agree across caches. The 306 binding tracks resolve to 267 distinct proteins.
Two modified POLR2A tracks remain unassigned. The preliminary count of 268 included
the unresolved-identity bucket; 267 is the verified protein count.

| Quantity | Expanded graph |
|---|---:|
| Gene activity nodes | 18,522 |
| AG binding proteins | 267, previously 55 |
| Unique directed gene pairs across evidence types | 379,779 |
| Measured output genes with incoming links | 4,822 / 5,000 |
| FIT perturbations with any outgoing directed evidence | 115 / 1,703 |
| FIT perturbations reaching measured outputs in ≤2 edges | 107 / 1,703 |
| TUNE perturbations reaching measured outputs in ≤2 edges | 6 / 82 |
| HOLD perturbations reaching measured outputs in ≤2 edges | 10 / 272 |

AG proximal evidence uses the central two 1,024-bp bins of each archived 16-kb
gene-context profile. Same-protein tracks are averaged; the maximum of the two
bins must meet that protein's 95th percentile over 1,623 covered FIT gene contexts.
This defines an unsigned proximal candidate relation. It retains 156,423 edges
to 13,982 genes, including 4,501 measured outputs.

The element-resolved route keeps the existing element-local threshold rule,
restores every mapped binding protein, and joins additional published ABC targets
at exact cached coordinates. Region–gene links increase from 6,377 to 12,088.
This route yields 182,473 gene pairs reaching 1,827 measured output genes.

The complete curated source files add 23,171 unambiguously signed and 46,429
unsigned directed links after global identifier resolution and removal of self
edges. Conflicting signs remain unsigned. The receipt audits 24,492 unresolved
source records, predominantly named TF complexes such as FOS/JUN and NF-κB
combinations. Those complexes require an explicit activity representation.

AG alone still supplies outgoing regulator links for 48 FIT perturbations; the
115-source union includes curated evidence. Gene-context availability, downstream
target coverage, and coverage of intervention sources are separate quantities.
Upstream signaling and complex activity are remaining gaps for the other source
perturbations. No reverse regulatory edges or similarity edges were relabeled as
causal effects to increase that count.

## Joint model

A unit decrease at the perturbed source propagates over one- and two-edge paths
through four relation types. Each destination normalizes absolute incoming weight
with an additional unit null weight. Twenty path responses form a learned convex
mixture with a null route. The resulting activity vector retains all 5,000 output
positions and enters the shared student's input layer alongside identity and the
heterogeneous graph representation. It then traverses the existing nonlinear
student and donor retrieval head.

The heterogeneous graph, student, and scorer remain trainable. Optimization uses
the existing full response objective, including its inherited teacher-alignment
term. There is no separate correction head or baseline-error target. Activity
input weights start at zero, preserving the successful checkpoint's query exactly;
activity-route gradients open after the input projection updates.

The sparse activity calculations and cached feature tensors stay on CUDA. Full
split and diagnostic minibatch graph packs are prepared once and reused on CUDA.
This keeps CPU topology preparation outside the optimization forwards.

## Bounded joint check

Both arms start from the successful heterogeneous checkpoint and its saved Adam
state, and take the same three FIT minibatches with the same donor hiding and
augmentation RNG. Learning rate remains 0.0003 with inherited group multipliers.
The activity parameters form an additional optimizer group. This is an integration
check, not a completed training comparison or an architecture-selection result.

| Model | TUNE PD | HOLD PD |
|---|---:|---:|
| Successful checkpoint, before continuation | 0.66250776 | 0.61885272 |
| Heterogeneous model, three continuation steps | 0.66251817 | 0.61872810 |
| Joint activity model, three matched steps | 0.66251611 | 0.61872894 |

Initial queries match bit for bit, and the first-step losses match. All three
steps have finite gradients without clipping. Activity-input gradient norms are
0.0002100, 0.0000690, and 0.0000689. Activity-route gradients are zero at the neutral
initialization, then 4.31e-7 and 2.21e-7. The existing student, heterogeneous graph,
and scorer each receive nonzero gradients at every step. Shared parameter update
norm is 0.14762 in both arms, confirming joint optimization.

The final graph build took 14.39 seconds. The joint probe took 30.16 seconds inside
the script (40.79 seconds including process startup and transfer), within its
90-second process cap. The tiny score difference between arms cannot establish a
generalization benefit. The successful checkpoint remains the reference; no full
training run or scheduled job was launched.

## Reproduction

- Builder: `tools/build_regulatory_activity_graph.py`.
- CUDA activity features: `tools/directed_activity_features.py`.
- Joint student integration: `src/rico/domain/joint_activity_input.py`.
- Matched probe: `tools/probe_joint_regulatory_activity.py`.
- Data and receipts: `activity_graph.npz`, `graph_receipt.json`, and
  `joint_activity_probe.json` in this report directory.
- Remote smoke checkpoint:
  `/home/machina/rico-controlstate-stopping-experiment/regulatory_activity_pilot/20260930/joint_activity_smoke.pt`.
  SHA256: `c8d81761a79436a9a73a13636de2dd0427dd7247468d42ca1a9a7e0cf59994c3`.

The receipts pin graph, script, checkpoint, and source hashes. This activity
construction is a predictive hypothesis. Reference-state binding is unsigned,
complexes remain unresolved, and the two-step model does not identify a causal
network or model long-term feedback dynamics.
