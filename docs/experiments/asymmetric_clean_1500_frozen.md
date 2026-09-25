> Current approval: see the repository-root FROZEN_MODEL.md. The corrected-key clean run 36140377724 is approved; the defective-prior legacy rollback is not.

> **Not the selected asymmetric model.** See [the frozen winner](../../FROZEN_MODEL.md). This historical evidence is retained unchanged below.

# Frozen clean asymmetric Hopfield, aligned with step-1500 MIL

Status: **FROZEN**, trained and independently replayed in GitHub Actions run
`36138438188` at code commit `2679748451ea21df45246cf4c44e4f1c52b5edc2`.
The canonical configuration is seed **123457**, epoch **30**, top-k **200**,
`adaptive_moderate` temperature. The canonical seed was fixed before scoring.

| Seed | TUNE Pearson-Delta | HOLD Pearson-Delta |
|---|---:|---:|
| 123457 | 0.336385771 | 0.567522144 |
| 123458 | 0.338411982 | 0.568963139 |
| 123459 | 0.336411163 | 0.567808256 |
| Three-seed mean | 0.337069639 | 0.568097846 |

The means average independently scored models, not an ensemble. All six TUNE/HOLD
prediction matrices replayed exactly in a fresh process, with separate NumPy
float64 correlation checks. Three synthetic contract tests passed before training.

## Exact shared upstream inputs

No upstream stage was rebuilt. The following four input files match the current
frozen Direct MIL configuration byte-for-byte, and all split/gene axes are checked.

- control_state: `abb27ebd81bc8655b9f6b1255f96997295506dfa60218aceec375073ed6844c3`
- ctrl19: `08207159fa838d793d05702b3578446fa018c4f950bb45f2bca1bd45edbd887f`
- family64: `121e48b76ca786b906c94988ad9df47a2ea0655519f96b168eb736d1dbf91c30`
- response_bundle: `ca774eef180eeb5f906d454adfa09a3a3b37a19b4b569dc95c8bfcdb64845a7c`

Family64 contains gene-family, the cloud-corrected PPI spectral prior, the repaired
`ppi_joung` GRN-source prior, and CORUM. It uses the MIL FIT-only 1% block-RMS
normalization floor and grouped-ridge recipe. PPI and GRN producer receipts are
retained. The exact 1500-step control-state artifact is used as requested; its
original solver metadata still says `converged=false`. This freeze does not
misrepresent that checkpoint as a converged control-state solve.

## Asymmetric model contract

The shared Hopfield encoder maps **Q=[0,0,Family64]** and
**K=[0,observed FIT Response64,Family64]** into normalized 128-dimensional vectors.
It is the existing 192->384->384->128 SiLU/LayerNorm architecture, not separate
query/key towers. Observed response appears in FIT keys only. FIT self-donors are
masked during the original donor-KL training. The response projection is the
MIL-compatible uncentered, unrotated FIT-only SVD64; its basis and normalization
are saved rather than recomputed during inference.

The upstream canonical Family64 file is shared exactly. Hopfield's own adapter
normalizes it on FIT and scales it by 1.4; the FIT observed-response block is
standardized on FIT and scaled by 0.8. These downstream transformations do not
change the canonical perturbation identity supplied to MIL.

All 1,427 FIT donors are eligible. The frozen TUNE-selected top-k and temperature
produce weights on their matched gene responses. The same FIT-trained gene-shift
ridge uses **predicted** control state on both TUNE and HOLD; its numerical outputs
match the MIL shift helper exactly. Observed query shift/control is not routed to
prediction. No PPI bonus, new graph, learned value head, Step03 correction,
dual-space blending, SNR weighting, or query Response64 is added.

This clean, shared-input model scores below the historical 0.570738 asymmetric
model, which used different prior artifacts. The old score is not assigned to
this freeze, and no further sweep was run to chase HOLD performance. HOLD is a
repeatedly inspected developmental benchmark. MIL weights and selected settings
are unchanged.

## Freeze and recovery

Configuration: `configs/frozen_asymmetric_hopfield_clean_1500_2026-09-25.json`.
Immutable tag: `asymmetric-hopfield-clean-1500-20260925`.
Viper Cloud owner/workspace: `pvd232/rico_rebuild`.
Snapshot: `519d73f7096c8bcaf164c3eaed4d89d107b390897edd532ae805489ba044f2d8`.

All **37 cloud files** were verified. Actions artifact **10866370453** contains
the full frozen capsule: checkpoints, shared MIL inputs, response basis,
normalizers, donor values and axes, predictions, selections, source YAML, code,
and verification records. The pinned execution is standalone Actions, not a
claim of native Viper-stage execution.

Inference is available through `FrozenAsymmetricHopfield(capsule_directory,
seed=123457, device='cuda')`; call `.predict(canonical_family64,
predicted_control_coefficients)` with rows aligned from the shared MIL pipeline.
The capsule checks its frozen file hashes before use. The ordinary inference
API needs no TUNE/HOLD response truth. Benchmark replay uses
`python -m rico.commands.freeze_asymmetric_clean verify --output CAPSULE` on L4.

## Source cleanup

Five retired one-off graph experiment scripts (**2,459 lines**) and six associated
launch workflows were moved into `archive/retired_graph_experiments/`. Nothing
was deleted. They have no references from retained source or tests; historical
replay is preserved at the preceding commits. Shared MIL, prior, control-state,
and existing Hopfield modules were left unchanged. The two obsolete whole-stack
sweeps were sent cancellation requests when this freeze took priority.
