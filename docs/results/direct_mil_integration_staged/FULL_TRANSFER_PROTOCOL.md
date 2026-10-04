# Complete recipe transfer: bounded package test

User authorized a quick faithful implementation of the omitted dependencies.
Run one teacher seed123460 and two matched student123460 arms on the L4:
complete package without graph, and complete package with spectral-G+GenePT.
Primary endpoint is fixed student32; student16 is a diagnostic. No sweep,
automatic promotion, or claim of multi-seed confirmation.

## Frozen dependencies

The fully aligned baseline remains authoritative: restored treated cells,
current controls, FIT/TUNE/HOLD axes,5000 genes, rebuilt210 response coefficients
and decoder, shared176 biological identity, valid FIT-cell normalization,
192-cell bags, predicted controls, shift ridge10000 and gain1. Source is the
verified stage-one Viper revision08c07edeb301b05416b616f68b33aa347955158e10a476bbe924bd5fc3f57fe9.
Canonical baseline HOLD0.5895896176869082; TUNE0.36634776242564815.

## Transferred recipe

- Predicted Control64 joins the full176 biological identity in the teacher.
  FiLM gamma and beta condition cells before four-head self-attention/pooling.
- Fresh teacher15 epochs: direct standardized coefficient and gene MSE,
  self-excluded retrieval standardized coefficient MSE and0.2 correlation.
  Add cosine anchoring to normalized FIT-standardized-response SVD128:
  weight1 through5, linearly fading to0.1 at15. Freeze teacher for students.
- Original two-hop spectral response graph; observed FIT nodes clamped;
  learned message matrix and mixing coefficient; GenePT64 linear addition on
  unknown nodes. Reuse the verified operator and A-aligned graph coordinates.
- One shared learned192x192 scorer on normalized response128 and biological64;
  identity initialization, initial temperature0.115, Gram penalty0.1/192.
- Students32 epochs: LR0.001 through8,0.0003 through16,0.0001 through32;
  scorer matrix0.03x, log-temperature0.1x. Batch128, clip5, AdamW.
- Hide20% of donors, including every current minibatch query, consistently
  from retrieval, observed graph clamps and exact eligible-top16 KNN seeds.
- Training-only exact affine FIT response readout: standardized210 targets,
  float64 solve, ridge0.01, unpenalized intercept, objective weight0.1.
  Ordinary unmasked self-excluded FIT graphs feed this auxiliary, matching B.

## Necessary integration adaptations

This is a faithful transfer of the mechanisms, not a replay on B's old inputs.
The teacher condition is176+64 rather than64+64 so interaction112 is retained.
The scorer uses A's trainable H176->64, with its0.1 anchor and3x student LR,
instead of discarding interaction112 and consuming raw Family64. Student
initialization, including input interaction scaling, remains A's. The zero
graph input is split into a separate affine operation, preserving exact
graph-on/off initial predictions. All adaptations are explicit in receipts.

## Review and verification

Preflight checks predicted-control provenance hash and split axes; baseline
replay; zero-FiLM teacher parity; graph-on/off initial prediction equality;
mutation of hidden responses/keys cannot alter graph seeds or retrieval;
unmasked episodic graph equals stage one; teacher gradients reach Control64,
interaction112 and gamma; student gradients reach all new graph/scorer paths;
VarPro envelope gradients equal differentiation through the exact solve.
All four saved checkpoints must replay exactly in a fresh process and every
upstream source hash must remain unchanged. Numerical fitting uses FIT only.
HOLD is reported as a development endpoint, not an independent test.

The graph-on/off contrast estimates the conditional graph contribution. Their
contrasts to the baseline estimate package effects; neither identifies each
teacher, optimizer, scorer or regularizer contribution separately.
