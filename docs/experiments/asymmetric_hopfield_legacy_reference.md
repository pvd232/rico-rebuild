> Historical reference only. The previous promotion was withdrawn because it retained defective GRN priors. See [the current model](../FROZEN_MODEL.md) for the approved clean freeze. Original immutable tag preserves this historical card.

# Frozen asymmetric Hopfield: start here

**Selected model: original raw asymmetric Hopfield, HOLD Pearson-Delta 0.5707383156.**
This is the retained winner of the original-versus-cleaned restoration comparison.
It is not the 0.5675/0.5680 clean-input reconstruction, not the PPI-bias variant,
and not the separate MIL model. No new training or parameter selection occurred.

The machine-readable entry point is [models/asymmetric_hopfield_winner.json](models/asymmetric_hopfield_winner.json).
The immutable code tag is `asymmetric-hopfield-winner-20260925` on branch `freeze/asymmetric-winner-20260925`.

## Exact configuration

The canonical checkpoint is **seed 123457, epoch 60, top-k 1200**, with the original
`adaptive_moderate` temperature: tau = 0.04 + 0.26 * sigmoid(25 * (0.70 - maximum_similarity)).
It is one shared 192 -> 384 -> 384 -> 128 SiLU/LayerNorm encoder with L2-normalized outputs.
Queries are `[0,0,Family64]`; FIT keys are `[0,observed Response64,Family64]`.
All 1,427 FIT donors are eligible; the selected top 1,200 supply the gene readout.
No PPI score bonus, Step03 correction, dual-space blending, SNR correction, learned value head,
or observed query response is used.

The **memory-key** response field is `control_coefficients_fit`, projected by the historical
uncentered float32 SVD and standardized on FIT at scale 0.8. The **donor-KL target** uses
`coefficient_targets_fit`. These are distinct quantities and must not be substituted.
The existing key descriptors are packaged directly; no SVD is rerun at inference.
Family64 uses its historical FIT mean/std (std <= 1e-6 replaced by 1), at adapter scale 1.4.
Prediction is the weighted FIT `matched_delta_fit` plus the original penalty-0.1 gene-shift ridge.
Both TUNE and HOLD use predicted control state, never observed query shift/control.

| Seed | TUNE PD | HOLD PD | Role |
|---|---:|---:|---|
| 123457 | 0.3341343701 | 0.5707383156 | Canonical deployed checkpoint |
| 123458 | 0.3332498670 | 0.5717051029 | Replication, not selected by HOLD |
| 123459 | 0.3336601555 | 0.5696544051 | Replication |
| Mean | 0.3336814642 | 0.5706992745 | Mean of separate models, not an ensemble |

## Evidence and provenance

Actions run **36147245854** completed export, fresh-process replay, and cloud publication.
All three historical HOLD prediction matrices reproduced **bit-for-bit**, every checkpoint's
parameters and policy matched the originals, and independent NumPy float64 scoring agreed.
The original canonical scalar and the three-seed mean reproduced exactly. The fixed analytic
shift coefficients were materialized from the original FIT inputs; the stored HOLD shift
matched exactly. No encoder retraining, new penalty search, seed substitution, or upstream
prior rebuild was performed.

Read the [source lock](archive/provenance/asymmetric_hopfield_winner/source_lock.yaml) for every source's
original path, packaged path, size and SHA256; the [verification receipt](archive/provenance/asymmetric_hopfield_winner/verified.json)
for numerical checks; and the [capsule manifest](archive/provenance/asymmetric_hopfield_winner/capsule_manifest.json)
for every packaged file hash. The [cloud receipt](archive/provenance/asymmetric_hopfield_winner/cloud_snapshot.ref.json)
binds the full immutable output bundle.

The provenance chain is original model commit `eb529e1f417c624309a1c8c820838e27fcec9244`,
exact three-seed checkpoint reproduction run `36084977206`, historical HOLD verification
run `36086388239`, then this preservation/replay run `36147245854` at
`157e6800147075ebcc392370884a1dbc8db75711`.
Both the historical source implementation and the packaging source are archived in the capsule.

Viper Cloud: **pvd232/rico_rebuild**; bucket `mantra-mlfg-prod-uscentral1-8e7a`; prefix `viper`.
Snapshot revision: `446667ed2cbc3815f913a6000a312f2119ab9d26a2c48d26e6a1f6e454ecb88d`.
Model prefix inside that snapshot: `models/asymmetric_hopfield_winner/36147245854/`.
All **48 published files** passed cloud verification. This is standalone Actions
execution pinned in Viper Cloud, not a claim of native Viper-stage training.
The Actions mirror is artifact **10869857997**, named `asymmetric-winner-36147245854`;
its 90-day retention does not replace the Viper snapshot as the durable reference.

## Restore and replay

Use the tagged checkout and its recorded environment (including the installed Viper dependency).
The original bitwise GPU checks ran on NVIDIA L4; different numerical environments are not
promised bitwise parity. Download the capsule to a new empty directory:

```bash
git checkout asymmetric-hopfield-winner-20260925
gh run download 36147245854 --repo pvd232/rico-rebuild \
  --name asymmetric-winner-36147245854 --dir /absolute/path/asymmetric-winner
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 python tools/freeze_asymmetric_winner.py verify \
  --output /absolute/path/asymmetric-winner
```

For inference, `FrozenAsymmetricHopfield(capsule, seed=123457, device='cuda')` from
`rico.domain.asymmetric_hopfield` accepts the **historical** canonical Family64 rows and
predicted control coefficients from the pinned historical control predictor. Call
`.predict(family64, predicted_control)`. Do not pass the cleaned MIL features into this checkpoint.
The preserved `queries.npz` supplies aligned benchmark inputs; ordinary prediction does not read
response truth. The scorer is separate. Freeze manifest hashes protect runtime artifacts.

## Deliberate limitations and rejected replacements

**The winner intentionally retains historical prior bytes, including the known legacy GRN
preprocessing defects. It is not the cleaned PPI/GRN Family64 used by the current MIL model.**
Source identity, preprocessing and model-specific response semantics are frozen together.
Sharing file names, dimensions, or split axes is not evidence of equivalent representations.
MIL's own configuration and weights remain unchanged.

Run `36138438188` (HOLD 0.5675221444) is superseded because it used the wrong Hopfield key field.
Run `36140377724` (HOLD 0.5679823375) restored that field but retained different clean upstream
inputs; it is a non-selected alternative, not the preferred model. Their original evidence and
tags remain untouched. The root entry point here supersedes prior README preference statements.
HOLD has been repeatedly inspected during development. The checkpoint and retrieval policy were
originally selected on TUNE; the user's restoration decision follows the already observed
comparison. No untouched-test or global-best-across-model-families claim is made.
