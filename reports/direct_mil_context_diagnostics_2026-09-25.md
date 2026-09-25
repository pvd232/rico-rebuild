# Frozen context mechanism diagnosis

Run **36180141665**, source **6f5559847780967199104849b314707f0e612610**, dedicated **mantra-rico-l4-regular-2**. All nine selected checkpoints were evaluated without optimizer steps. Run, fresh-process verification and durable publication succeeded. No production promotion.

## Functional intervention

The FIT-mean intervention replaces every node context before recomputing both query and FIT-donor identities. It removes perturbation-specific context variation while retaining the shared offset. Scores below average the same three seeds.

| Arm | TUNE original | TUNE FIT mean | HOLD original | HOLD FIT mean |
|---|---:|---:|---:|---:|
| Dense | 0.329265417 | 0.329264946 | 0.549283362 | 0.549278321 |
| Sparse | 0.329233505 | 0.329233317 | 0.549343553 | 0.549335970 |
| Sparse + AdaPert losses | 0.329995016 | 0.329994920 | 0.549995138 | 0.550002955 |

Mean TUNE changes are below 0.000001 in every arm. This does not imply exactly identical predictions: relative coefficient Frobenius changes are 0.00043–0.00147, and the largest individual TUNE Pearson change is about 0.00146. Three seeded within-split context shuffles likewise have negligible aggregate effects. The zero-context lesion is separate because it changes the common offset and subsequent LayerNorm calibration.

## Location of degeneration

The graph preserves heterogeneous node representations. In canonical sparse seed123460, centered energy fraction changes from **0.8964** at the fused input to **0.8691** after layer4; centered stable rank changes from **9.578** to **8.868**. Mean node cosine after layer4 is **0.1282**. These measurements do not support severe whole-GNN oversmoothing.

The pooled context is very different: canonical sparse centered energy fraction is **0.00004369**, rank **2.587**, and cosine **0.999956**. Canonical AdaPert-loss context fraction is **0.00003125**, rank **2.403**, and cosine **0.999969**. The dominant loss of perturbation-specific variation occurs in selection/pooling.

After removing per-query score constants, the query-by-node interaction fraction is **0.000741–0.000801** across sparse seeds, and **0.000367–0.000849** across AdaPert-loss seeds. Fixed node popularity explains the remainder. Thus a mathematically query-dependent scorer can still learn nearly query-independent preferences; the corrected relation gate alone does not guarantee useful conditioning.

## Sampling and alignment

Canonical sparse query-interaction RMS is only **0.02269 times** unit-Gumbel standard deviation. With graph and dropout fixed, consecutive masks for the same query have mean Jaccard **0.08544**, essentially the between-query value **0.08549**. Deterministic masks across different queries have Jaccard **0.98232**. Noise is creating most of the sampled mask diversity.

Sixteen-draw prediction averaging reduces mean TUNE by **0.00006779** for sparse and **0.00004009** for AdaPert-loss models, with reductions in all three seeds. HOLD changes are respectively **+0.00001148** and **−0.00001934**. These are small conditional inference effects, not proof that deterministic training will improve transfer. The dense zero-noise control is exactly invariant.

The signed-response projection begins with centered stable ranks **7.191, 7.375, 6.345** and ends at **1.00452, 1.00446, 1.00414** in the AdaPert-loss arm. Its trained mean pairwise cosine is **0.9948–0.9953**; rank alone would not establish near-constant direction. Its unused counterpart in other arms remains exactly at initialization. Jointly learning both sides permits a nearly constant directional alignment target. Freezing the initial map restores its geometry by construction; useful context variation and transfer must improve before calling the mechanism repaired.

The auxiliary losses are connected. On one fixed FIT minibatch per seed, weighted alignment gradient norm is **0.294–0.569 times** base gradient norm on selector parameters, with cosine **+0.124 to +0.234**. Weighted non-DEG gradient norm is **0.144–0.169 times** base norm with cosine **−0.449 to −0.371**. These local diagnostics justify investigating objective geometry; they do not justify treating scalar loss magnitudes as gradient importance or immediately retuning coefficients.

## Fixed next comparison

The decision was made from TUNE, FIT and label-free diagnostics before inspecting these HOLD intervention scores. Run two isolated repairs, three paired seeds each, at the unchanged 8/16/32 checkpoint schedule:

1. Freeze the signed-response projector at the identical original seeded matrix; retain existing sparse sampling and AdaPert losses.
2. Train sparse selection with deterministic hard-forward masks; retain the existing straight-through derivative, graph dropout and base loss.

Reuse the previously selected epoch8 controls. Do not combine repairs or search loss coefficients in this comparison. Select using mean TUNE and positive gains in at least two of three paired seeds. Then compare the full AlphaGenome initializer with the selected mechanism, preserving all shared initial parameters and downstream RNG state. Full vectors already contain log1p values and retain all 138752 coordinates.

## Verification and provenance

Fresh-process verification reproduced all baseline prediction fields and **54 deterministic model/intervention cases** exactly. It checked **183 prediction files**, all saved Pearson calculations and decoder outputs with **zero maximum error**. Seven Monte Carlo cases passed saved-mean and conditional-variance identity checks. Model weights and RNG preservation have separate CPU observers. Numeric hot paths run on GPU; no cell-level data was re-ingested.

Diagnostic manifest SHA256: `fc3d13209d6585979588ae784b2ba704c51e103c739974ae6560bf526323c8db`.

TUNE diagnostic SHA256: `0a7c260520da37daef122f2f899b227b13b9af98ed3403bc04e6dc0a6b2fccbf`.

Verification SHA256: `47d1a1a3747d63abe0674f6412fc28d35e05dbb89e55d2e8c30c4c8ba88f6040`.

Viper snapshot `25cebf7d1ae76b67040e45a5f1d57bf53dec09e1aed5682512dfaa4ce5aef675`: **216 files, 894706137 bytes**, every cloud file verified.

HOLD has been observed in development and these descriptive results are not an untouched final evaluation. The current Control64 reference remains about **0.57471 HOLD**; the **0.62** target remains unmet.
