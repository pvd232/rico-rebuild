# GEARS split protocol and exact membership audit

## Published definition versus one saved split

Roohani, Huang and Leskovec, Nature Biotechnology, DOI 10.1038/s41587-023-01905-6,
report five random data splits for the single-perturbation comparisons (Fig. 2).
Supplementary Note 10 uses 75% of genes for TRAIN+VAL and 25% for TEST, then
90% of the TRAIN+VAL genes for TRAIN and 10% for VAL. For single perturbations,
this is nominally 67.5% TRAIN / 7.5% VAL / 25% TEST, with integer rounding.
Controls are added to training and are not counted as treated perturbations.
The paper's main text describes 1,092 K562 perturbations. There is no single
universal original GEARS test membership independent of seed and input universe.

The author figure-generation notebook selects run names gears_seed1 through
gears_seed5. The authored fig2_train.py uses prepare_split('simulation', seed).
The December 2023 version explicitly names GEARS v0.1.1. The January 2023 source
uses the same simulation call. The pinned paper-repository DataSplitter and
PyPI v0.1.1 DataSplitter produce identical memberships in every case tested below.

## Exact gene-by-gene replay

Execute only the inspected official DataSplitter class and its three gene-label
helpers, with the released defaults. Compare normalized gene sets, not just counts.
The two input universes are the released 1,087 assigned genes and the native
1,092 conditions before the five documented vocabulary exclusions.

| Seed-1 splitter input | Treated TRAIN / VAL / TEST | Exact equality established |
|---|---|---|
| Released 1,087-gene universe | 733 / 82 / 272 | All three TxPert released gene sets |
| Native 1,092-gene universe | 737 / 82 / 273 | Original RICO 273-gene HOLD set |

The two seed-1 TEST sets overlap in only 79 genes. Removing five candidate genes
and regenerating a seeded random split changes the sampling problem, not merely
five final rows. The removed labels are C14orf178, C7orf26, FAU, RPS10-NUDT3, SEM1.
Re-running the authored splitter after removing those five reproduces all released
TRAIN/VAL/TEST memberships exactly. This is a demonstrated computational relationship;
it is not an assertion that a specific author physically performed those exact steps.

Our original full 1427/357/273 partition is NOT the entire GEARS partition: only
its HOLD matches the 1092-universe seed-1 TEST. Our newer 733/82/272 and expanded
1703/82/272 experiments both use the same released TEST; the expansion differs
from GEARS in training membership by adding the omitted 970 targets.
The five-seed audit is saved with complete reconstructed lists. For the 1087
universe, TEST overlaps with released TEST are 272,65,62,59,63 for seeds 1..5.
The corresponding overlaps with original HOLD are 79,56,65,74,65.

## Evidence boundary

This confirms the published splitting rule and exact code-generated set matches.
It does not certify the archived membership file used by every original figure
checkpoint. Those original figure-run cache files were not recovered. GEARS loads
an existing split cache when present; re-generation is not proof of old-cache bytes.
Supplementary Note 9 independently describes 1093 conditions, 821 training and
272 test for its clustering analysis. Those summary counts do not uniquely identify
memberships and are not silently reconciled with the loader/reconstruction counts.
Author-supplied raw cache recovery would be needed for that stronger historical claim.

Reproduce: `python provenance/response_objective/gears_split_audit/replay_memberships.py`.
The script invokes the pinned authored implementation, checks it against the second
pinned implementation, checks every partition is disjoint/exhaustive, and asserts
all released seed-1 memberships and the original HOLD match. It never fits a model.
Source URLs, revisions and extracted-file hashes are stored alongside the comparison.
