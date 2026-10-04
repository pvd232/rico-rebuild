# Curated GRN, AlphaGenome context and DepMap response messages

The accepted Interaction112-topology baseline has mean HOLD PD 0.6184216335
over student seeds 123460, 123461, 123462, with teacher 123460 fixed. The
population is historical treated cells and current 5-MAD controls; expanded
1703/82/272 perturbation split. No ensemble or teacher retraining.

Seven separate residual matrices map neighbor-minus-query response64 messages
into the existing graph64: activation upstream/downstream, repression
upstream/downstream, unsigned upstream/downstream, and symmetric DepMap.
All output matrices start at zero. Sign denotes a separate learned operator;
repression does not negate an entire response vector. The existing nonzero
graph64-to-student projection transmits gradients immediately.

For relation r, m_i^r = sum_j a_ij^r (v_j-v_i) / d_i^r, with zero for an
empty neighborhood. d is the original unmodulated degree. v is an eligible
FIT donor response or the existing Family64-KNN proxy plus learned GenePT64.
Query responses and the shared 20% hidden donor set are excluded from all
retrieval episode paths. The existing exact-ridge reconstruction auxiliary
retains its ordinary full-FIT leave-one-query-out graph contract.

Curated source: 319 activation, 74 repression, 480 unsigned TF-to-gene edges,
reindexed by pinned HGNC IDs. Both traversal directions use the same TF's
binding track at the target-gene promoter. DepMap: pinned 24Q4 positive
coessentiality top20 symmetric union, 63,178 binary directed edges, unchanged.
No new edge cap, GRN sign inference, or response-derived topology is introduced.

AG uses the authenticated existing cache, its embedded channel labels and
TSS intervals. It averages bins 56:72 (TSS +/-1024 bp), applies log1p,
standardizes each of 306 channels with FIT statistics, then averages normalized
channels for each canonical protein. 267 protein identities are mapped; two
phosphorylated POLR2A labels are not treated as additional regulators. Equal
channel weighting preserves tagging evidence without asserting assay equivalence.
The original API revision is unrecorded; the exact cache bytes are pinned.

AG multiplier = 1 + eta * available * sigmoid(z), eta >= 0, initially zero.
Projected Adam updates eta directly; no zero-derivative ReLU parameterization.
Missing evidence leaves the edge unchanged. Multipliers are bounded between
1 and 1+eta; this does not bound eta itself, whose value and gradients are logged.
Normalization SD floor is max(1e-6, 1% median nonconstant FIT channel SD), with
floored channels disclosed. No raw value clipping. 576/873 curated edges and
28/70 regulators have usable matched tracks. This is predicted promoter context,
not proof of K562 causality or distal regulatory absence.

Screen: control, DepMap, GRN, GRN+DepMap, GRN+AG, GRN+AG+DepMap, seed123460.
Each arm starts from the same saved student, resets AdamW and trains eight
epochs at 0.0003, with existing metric0.3, temperature0.1 and balance30 LR
multipliers. Eta uses 0.0003, no weight decay. Identical donor hiding, row order
and feature-noise RNG streams. Frozen readout: temperature multiplier0.975,
response gain2, control-shift ridge100. No checkpoint sweep or calibration.

Compare against both the archived baseline and the matched continued control.
Confirm a selected candidate against continuation on the remaining canonical
seeds; if AG appears useful, use a coverage-preserving wrong-regulator track
control. TUNE is primary; HOLD can break near ties as explicitly requested.
HOLD is development evidence. All arms and failures remain in the receipts.

Required checks: baseline prediction equality; poisoned excluded responses
cannot affect graph inputs or queries; optimized KNN equals direct masking;
zero output matrices have nonzero first-step gradients; eta gets a derivative
after a projection update; reverse traversal preserves TF/target binding pair;
singleton edges retain modulation; all trained predictions replay exactly.

Diagnostics: each loss and parameter group has gradient L2/RMS, parameter norm,
relative norm and total-norm fraction. Every step records clipping, signed eta
gradient/value, relation-output/base ratios and magnitude/nonfinite watch.
Fixed probes at epochs0/1/4/8 and the first training batch each epoch record
response and GenePT messages, residuals, AG promoter/log1p/standardized/protein
features, support and multipliers, with retained feature sensitivities.
All306 per-channel magnitude/gradient arrays are saved. Frozen-input gradients
are sensitivities, not updates to AlphaGenome. Parameter update norms are logged.
Nonfinite values stop immediately; total gradient >max(50,20*initial) or any
relation/base norm >10 for three successive steps stops that arm for diagnosis.
Response-magnitude quartiles and HGNC-family error profiles are saved.

Execution is confined to the serialized mantra-rico-l4 GitHub Actions runner.
Every input, checkpoint and prediction is hashed; results are replayed in a
fresh process and published to Viper before any candidate is promoted.

## Targeted follow-up after the initial screen

Run36642732215 showed continued control HOLD0.616405 versus frozen0.617088
on seed123460. GRN+DepMap recovered0.000165, while the AG increment was
approximately zero. To isolate new-prior learning from existing-weight drift,
`grn_depmap_frozen` and `grn_ag_depmap_frozen` keep all baseline weights frozen
and optimize only the seven new output matrices and AG strength. Same eight
epochs, objective, data draws and LR. This is a disclosed follow-up prompted
by the continuation regression, not part of the initial six-arm screen.
