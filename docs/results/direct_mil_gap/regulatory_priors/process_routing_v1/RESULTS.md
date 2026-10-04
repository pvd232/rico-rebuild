# Selective routing: stable implementation, weak influence and dense support

**The corrected router provides no meaningful improvement in this fixed short
screen.** Entmax and softmax finish within 1.1e-8 HOLD of each other; permuting
entmax assignments changes HOLD by 1.36e-7. The inherited propagated reference
scores slightly higher. A zero-training audit identifies a concrete limitation:
only 2,087 of 81,808 candidate messages can reach this program readout, and
entmax excludes none of those relevant edges for any evaluated identity.

The bounded null rule, optimizer continuation and joint gradients work. The
configuration fails to establish useful sparse selection. Preserve the working
shared/direct-program architecture and stop this router at the screening stage.

[Successful training and replay run](https://github.com/pvd232/rico-rebuild/actions/runs/36801279623)
· [Zero-training support audit](https://github.com/pvd232/rico-rebuild/actions/runs/36802405563)
· [Protocol](PROTOCOL.md) · [Methods and derivations](METHODS.md)
· [Every score and intervention](ALL_SCORES.md) · [Receipts](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_routing_v1/github_receipt.json)

## Fixed matched comparison

Every arm starts from the same verified program checkpoint and receives six
128-query updates with identical FIT identities, hiding masks and randomness.
The original terminal route remains at depth twelve. AG context, backbone,
U/V and decoder train jointly under the unchanged full objective; teacher
alignment remains one. Parent optimizer moments are restored before adding
the new scorer. Routed arms have 2,044,287 parameters, 3,558 above the references.

| Arm | Initial TUNE | Initial HOLD | Final TUNE | Final HOLD |
|---|---:|---:|---:|---:|
| Direct programs | 0.663576454 | 0.619985881 | 0.663927919 | 0.620062416 |
| Legacy propagation | 0.663589919 | 0.620002092 | 0.663947641 | 0.620082071 |
| Softmax routing | 0.663590390 | 0.620001819 | 0.663949270 | 0.620080570 |
| Entmax routing | 0.663590644 | 0.620001853 | 0.663949579 | 0.620080559 |
| Entmax, permuted gates | 0.663590126 | 0.620001681 | 0.663949104 | 0.620080423 |

The parent replays at TUNE 0.663589919448 / HOLD 0.620002092137. The small
improvement from that parent is common to the continuations. Router-specific
comparisons are much smaller:

| Paired HOLD difference | Mean | Conditional identity-bootstrap 95% interval |
|---|---:|---:|
| Softmax minus direct | +0.000018154 | [-0.000009709, +0.000050815] |
| Entmax minus direct | +0.000018143 | [-0.000009768, +0.000050654] |
| Entmax minus softmax | -0.000000011 | [-0.000000188, +0.000000145] |
| Entmax minus permuted gates | +0.000000136 | [-0.000000284, +0.000000569] |
| Entmax minus legacy | -0.000001512 | [-0.000004110, +0.000000343] |

All these intervals include zero. They are conditional on one seed and parent;
they do not measure training variability. HOLD is development evidence.

## Why this did not meaningfully test sparse transmission

The original program pools 14,284 named process states. The experimental router
was deliberately isolated to that program, while the original terminal route
continued independently. Reverse reachability over the actual directed graph
finds the following potential access to the program readout:

| Optional relation family | Candidate edges | Can reach program readout at depths 2 or 12 |
|---|---:|---:|
| Product to activator | 1,433 | 1,433 |
| Product to inhibitor | 654 | 654 |
| All other whitelisted optional relations | 79,721 | 0 |
| Total | 81,808 | 2,087 (2.55%) |

The result is identical at depths 1, 2, 4, 8 and 12. More recurrence therefore
cannot resolve this readout-access limitation. Structural reachability is an
upper bound on influence: feasible masks, gains and actual source activity still
matter. The separate old terminal route continues using its original evidence;
AG region/occupancy/cis context remains active and trainable. This limitation
concerns where the new gates can affect predictions.

The support audit covers every identity in all three splits. Entmax keeps every
candidate edge strictly positive throughout FIT and HOLD. In TUNE it produces
84 zero query-edge pairs out of 6,708,256, retaining 99.9987478%. All 84 zeros
occur outside the readout-reaching subset. **Every one of the 2,087 potentially
relevant edges remains positive for every FIT, TUNE and HOLD query.** Thus the
entmax parameterization operated with fully dense support on the effective
program subgraph at this endpoint.

The fixed permutation can move 72,587 edges overall, but only 916 of the 2,087
readout-reaching edges. The other 1,171 relevant edges occupy singleton control
strata. The assignment comparison consequently has a narrower effective scope
than its total edge count suggests. The audit took 9.44 seconds, read saved
checkpoints and graph data, and performed zero training updates or accuracy
selection. Exact counts are in [support_audit.json](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_routing_v1/support_audit.json).

## The shared program still helps; optional routing contributes little

| Saved arm | Full HOLD | Program disabled HOLD | Program propagation disabled HOLD | Optional routing disabled HOLD |
|---|---:|---:|---:|---:|
| Direct | 0.620062416 | 0.619232869 | 0.620062416 | — |
| Legacy | 0.620082071 | 0.619231790 | 0.620079303 | — |
| Softmax | 0.620080570 | 0.619231794 | 0.620078161 | 0.620081013 |
| Entmax | 0.620080559 | 0.619231790 | 0.620078092 | 0.620080942 |
| Permuted entmax | 0.620080423 | 0.619231794 | 0.620078238 | 0.620081088 |

Removing the entmax arm's shared program lowers HOLD by 0.000848769. Removing
only its optional routed messages changes HOLD by +0.000000383. Its program
prediction influence is 6.1225% of the fixed FIT-reference RMS on HOLD; optional
messages contribute only 0.03059% in the same units. The direct program retains
a positive 0.000829547 HOLD contribution at its saved checkpoint. These
interventions support preserving the shared program.

First-step optional-message RMS was exactly matched at 0.000153198693 state
units on the 128-query FIT monitor. Fixed calibration scalars were 1.000000
(softmax), 0.885543 (entmax) and 0.940901 (permuted). This scalar match includes
messages outside the program readout. It is therefore a limited calibration
statistic for this architecture; observed prediction influence is reported
separately. Entmax and permuted optional-message influence on HOLD were
0.03059% and 0.03126%, respectively.

| Arm | Initial optional prediction RMS on FIT | Final optional prediction RMS on FIT |
|---|---:|---:|
| Softmax | 0.02632% | 0.02615% |
| Entmax | 0.02523% | 0.02569% |
| Permuted entmax | 0.02527% | 0.02382% |

Percentages use the fixed FIT-reference prediction scale. The equal initial
message RMS does not make these prediction influences exactly equal.

On the FIT monitor, routed messages are nonzero for 80/128 identities, while
the program is nonzero for 109/128. Corresponding TUNE counts are 63/82 and
77/82; HOLD counts are 186/272 and 243/272. These counts match across the three
routed arms. Equal counts establish comparable coverage counts; the audit does
not claim identical per-identity message geometry.

## Training, stability and cost

The first actual prediction-loss gradient norm for the entmax scorer is
1.32e-7, compared with 0.00660 for U and 0.00111 for V. Scorer parameters change
by norm 0.01288 over six updates. These norms depend on parameterization and
dimension; together with the intervention measurements, they establish weak
prediction pressure despite a functioning gradient path. AG context and the
backbone receive nonzero prediction gradients and update in every arm.

All gradients are finite, the largest total gradient norm is 0.24241, and zero
steps are clipped. The entmax sampled FIT score rises from 0.429764483 to
0.432434806. Its mean weighted loss terms are alignment 0.241310, deployed gene
correlation 0.0968373, reconstruction 0.0938346, coefficient 0.00208852 and metric
regularization 0.000623535. Full per-step terms are retained in each arm's JSON.
The minibatches differ, so a first-to-last loss change alone is not a convergence
test.

The FIT-only check selected two recurrent steps: maximum relative state error
versus twelve was 1.30e-5, prediction RMS error 1.29e-7 FIT-reference units, whole
gradient error 2.06e-7 and router-gradient error 4.20e-4. Each satisfies the
prespecified tolerance. This check concerns the initial continuation parameters;
longer training would require a renewed depth check. Measured final query-specific
contraction bounds are at most 0.40801. The looser global bound checked after
every update is at most 0.41550; all six post-update budget checks pass.

| Arm | Six-update training time | Steady forward / backward per update | Peak allocated CUDA memory |
|---|---:|---:|---:|
| Direct | 12.10 s | 0.491 / 1.225 s | 10.96 GiB |
| Legacy, depth 12 | 14.09 s | 0.571 / 1.441 s | 11.16 GiB |
| Softmax, depth 2 | 13.22 s | 0.516 / 1.363 s | 11.03 GiB |
| Entmax, depth 2 | 15.04 s | 0.654 / 1.504 s | 11.03 GiB |
| Permuted entmax, depth 2 | 15.07 s | 0.656 / 1.511 s | 11.03 GiB |

Steady timings average updates 2–6, excluding the first update's extra
prediction-gradient attribution backward. The training loops total 69.53
seconds. Individual complete diagnostic/training invocations take at most
51.24 seconds, excluding interpreter import time, and every 90-second process
cap passes. Startup, evaluation and export add to loop cost. Data, features and
active state stay on CUDA after loading; edges and batches use packed vectorized
operations. The entmax solver retains only its analytic-backward state. The
runtime is PyTorch 2.14.0+cu130 on NVIDIA L4 with CUDA 13.0.

Twenty-two focused tests pass. They cover normalization/gradient references,
null suppression, weak single-edge coefficients, signs, component minima,
stress masks, old-terminal parity and stability after updates. Parent optimizer
audits find no missing or duplicate parameters and no intentionally reset
moments. All five training-stream hashes match. Independent model reconstruction
replays mean scores within 3.61e-12 and per-identity scores within 3.95e-10.

## Decision and the next useful prerequisite

Stop this configuration after the fixed screen. Its numerical implementation is
valid, but its effective routed subgraph remains dense and its prediction
influence is too weak to justify additional training. This result does not
establish whether genuinely sparse, readout-connected routing can help.

Before another accuracy run, require a FIT-only gate that quantifies actual
readout-reaching transmissions, nontrivial sparse support on those transmissions,
and useful prediction influence. Review which supported biological states should
enter the shared readout, or restrict execution/calibration to the reachable
subgraph. Adding new state types to the readout or routing the old terminals is
a separate architectural intervention. Keep the current shared/direct-program
reference and the preserved AG context throughout that work.

The initial integration gate checked numerical validity and nonzero gradients.
It should also have required effective sparsity and readout access before the
accuracy comparison. That gap is recorded here rather than treating this screen
as a completed test of sparse biological routing.
