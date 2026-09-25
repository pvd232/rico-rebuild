# Approved clean asymmetric Hopfield — start here

**The approved model retains corrected PPI, repaired GRN, and the exact step-1500 MIL upstream artifacts.**
Broken legacy priors are not eligible for the freeze. The preceding promotion of the
historical 0.570738 model was an error and has been withdrawn; its artifacts remain
available for historical comparison only.

Stable entry: [models/asymmetric_hopfield.json](models/asymmetric_hopfield.json).
Full configuration: [models/asymmetric_hopfield_clean.json](models/asymmetric_hopfield_clean.json).
Immutable tag: `asymmetric-hopfield-clean-approved-20260925`.

## Model and source contract

One shared 192 -> 384 -> 384 -> 128 Hopfield encoder: query `[0,0,Family64]`,
FIT key `[0,observed Response64,Family64]`. The original Hopfield response-key
field is `control_coefficients_fit`, with its saved FIT-only, uncentered float32
SVD. The donor-KL training field is `coefficient_targets_fit`; they are not interchangeable.
No response basis is recomputed at inference.

Canonical seed **123457**, epoch **50**, fixed temperature **0.04**, requested
top-k **1600** capped to the **1,427 FIT donors**. No Step03 correction, PPI
score bonus, query response, or new graph model is introduced.

Family64, control state, predicted-control artifact, and response bundle are
identical to the clean frozen MIL stack. Family64 includes gene-family,
cloud-corrected PPI spectral, repaired `ppi_joung` GRN-source, and CORUM.
Both TUNE and HOLD use predicted control state and a FIT-trained gene-shift ridge.
MIL's own weights and selected settings are unchanged. The requested 1500-step
control checkpoint still records `converged=false`; this freeze does not alter that fact.

| Required artifact | SHA256 |
|---|---|
| control_state | `abb27ebd81bc8655b9f6b1255f96997295506dfa60218aceec375073ed6844c3` |
| ctrl19 | `08207159fa838d793d05702b3578446fa018c4f950bb45f2bca1bd45edbd887f` |
| family64 | `121e48b76ca786b906c94988ad9df47a2ea0655519f96b168eb736d1dbf91c30` |
| grn | `6fc3527edf5d81f2d054a8d72c6be886e3c4244a207c4dcc8158a29eecae7421` |
| ppi | `abc154a3df4e9b66d7a97f4b8ad3504f35563f4e7b0914ed33dca216418c5c6f` |
| response_bundle | `ca774eef180eeb5f906d454adfa09a3a3b37a19b4b569dc95c8bfcdb64845a7c` |

The repaired GRN is from run **36109862564**, not the defective one-row diffusion.
Its mathematical repair uses real nonnegative physical-network edges and proper
row normalization, with declared dangling-node handling. The original GRN/PPI
source records and their cloud identities are linked in the provenance directory;
this is not a claim of a new K562-specific regulatory assay or global identifier overhaul.

## Scores and verification

| Seed | TUNE PD | HOLD PD | Role |
|---|---:|---:|---|
| 123457 | 0.3339274522 | 0.5679823375 | Canonical |
| 123458 | 0.3351801923 | 0.5703031811 | Replication |
| 123459 | 0.3346004735 | 0.5687045999 | Replication |

Canonical HOLD is **0.5679823375**; three-seed mean HOLD is **0.5689967062**.
The historical 0.570738 score must not be assigned to this clean model.
No seed was switched on HOLD and no training was performed during this approval.

Training and initial verification completed in run **36140377724**. Approval run
**36148666017** rechecked all required source hashes against MIL and reproduced
all **six TUNE/HOLD prediction matrices bit-for-bit**, with independent NumPy
scoring. The strict clean loader also rejected both the broken-prior legacy
capsule and the superseded wrong-response-key capsule. Original capsules were not modified.
HOLD is a repeatedly inspected developmental benchmark, not an untouched test.

## Discoverable provenance and restore

[Source lock](provenance/asymmetric_hopfield_clean/source_lock.yaml),
[graph-source lineage](provenance/asymmetric_hopfield_clean/clean_graph_source_receipt.json),
[Family64 recipe](provenance/asymmetric_hopfield_clean/family64_source_contract.json),
[approval/replay receipt](provenance/asymmetric_hopfield_clean/approval.json), and
[cloud receipt](provenance/asymmetric_hopfield_clean/cloud_snapshot.ref.json).

The unchanged full model capsule (39 verified cloud files) is in Viper Cloud,
`pvd232/rico_rebuild`, revision
`2004a5168244e06e9cbac04400185406ca1df1e19ca5379f272ab576a393d005`,
model prefix `models/asymmetric_clean_step1500/36140377724/`.
The separately pinned approval links back to that immutable source capsule:
[approval cloud reference](provenance/asymmetric_hopfield_clean/cloud_approval.ref.json).

Restore using the existing Actions mirror (the Viper snapshot is the durable reference):

```bash
git checkout asymmetric-hopfield-clean-approved-20260925
gh run download 36140377724 --repo pvd232/rico-rebuild \
  --name frozen-asymmetric-clean-36140377724 --dir /absolute/path/clean-hopfield
```

From the tagged source, use `load_clean_asymmetric(capsule, seed=123457, device='cuda')`
from `rico.domain.asymmetric_hopfield`, then call `.predict(clean_family64, predicted_control)`.
The factory verifies the exact approved freeze manifest and all runtime artifact hashes;
it refuses a legacy or substituted capsule. Inputs must come from the pinned clean MIL
pipeline, not an old array with the same dimensions. The existing L4 precision and
thread settings are recorded in `frozen.json`; cross-device bitwise identity is not promised.

## Historical records

The 0.570738 legacy model and its old `asymmetric-hopfield-winner-20260925` tag are
historical references, **not approved defaults**. The old filename
`models/asymmetric_hopfield_winner.json` now redirects to the clean manifest without
a legacy fallback. Original legacy metadata is preserved under `models/history/`.
The first clean freeze (run 36138438188) is also superseded because it used the
wrong key field. Existing tags and historical numerical evidence were not rewritten.
