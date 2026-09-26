# Concatenated teacher identity — September 26, 2026

The 240D concatenation improved both TUNE and HOLD in seed 123460. TUNE increased by 0.001342 and HOLD by 0.001698 relative to the exactly reproduced Family64 baseline. This is a positive single-seed screen; the paired HOLD interval includes zero. The candidate freeze was not changed.

The concatenation is **Control64 (64) + PPI112 (112) + KNN–PPI–GNN/GenePT64 (64)**, in that order. These 240 coordinates pass through the identity MLP 240→256→128. Its output is added to each response cell's unchanged 64→256→128 embedding before four-head self-attention. Family64 is not an additional concatenated block. The student176 input and final Family64 retrieval term remain unchanged.

| Teacher identity | TUNE PD | Δ TUNE | HOLD PD | Δ HOLD |
|---|---:|---:|---:|---:|
| Family64 baseline | 0.347988726 | +0.000000000 | 0.574751385 | +0.000000000 |
| Control64 + PPI112 + graph/GenePT64 | 0.349330736 | +0.001342010 | 0.576449728 | +0.001698343 |

The 95% paired perturbation-bootstrap interval for HOLD improvement is [-0.002078, +0.005626], using 2,000 resamples over 273 HOLD perturbations. It does not measure variation across training seeds or model-selection uncertainty.

The concatenated arm beats the baseline on TUNE, and that comparison was recorded before opening HOLD truth in this run. However, the previous panel's graph/GenePT-only arm still has higher TUNE (0.350911 versus 0.349331). Across the combined experiments, TUNE would therefore still select graph/GenePT alone. Previous HOLD results were already known when this follow-up was requested; this is not a new untouched holdout.

The teacher ran the same 40-epoch budget and selected epoch 35 using FIT leave-one-out coefficient correlation. The student ran exactly 16 epochs. Teacher parameters increased from 269,778 to 314,834; the only wider layer is the first identity projection (+45,056 weights). All common initial parameters, batches, objectives, response cells, memory, decoder, and control shift were retained. Descriptor blocks reuse the exact prior values and scaling, without an additional normalization or learned upstream update.

The teacher's own FIT LOO correlation decreased from 0.738917 to 0.723408, despite improved downstream scores. That metric alone again fails to rank student generalization in these arms.

**Requested head-count comparison**

The earlier head-count ablation was run on exactly the standard Family64 + response64 configuration, with width 128 fixed:

| Heads | Dimensions per head | TUNE PD | HOLD PD | Δ HOLD |
|---:|---:|---:|---:|---:|
| 1 | 128 | 0.348215397 | 0.573859876 | -0.000891509 |
| 2 | 64 | 0.348393864 | 0.573438605 | -0.001312781 |
| 4 | 32 | 0.347988726 | 0.574751385 | +0.000000000 |
| 8 | 16 | 0.348326921 | 0.574482640 | -0.000268745 |

Two heads won that panel on TUNE; four had the highest HOLD. All paired HOLD intervals include zero. Head count changes the partition of Q/K/V and the attention scaling, with the same projection tensors and total parameter count. This does not establish four heads as optimal. [Full eight-arm report](../head_identity_ablation_20260926/RESULTS.md).

**Verification and provenance**

The cached baseline teacher keys were verified against the pinned keys and replayed exactly; its retrained student reproduced the canonical TUNE and HOLD scores exactly. All saved new teacher/student checkpoints reloaded with zero key, query, coefficient, and gene-prediction difference. Split axes, input shapes, finite values, baseline features, and upstream artifact hashes were checked. [Verification](runner_verification.json), [descriptor lineage](descriptor_manifest.json), [full precision results](results.json), [TUNE receipt](tune_freeze.json).

On the same 16 FIT bags used for the prior attention diagnostic, concatenation gave mean normalized attention entropy 0.540 and mean head-pattern cosine 0.061, compared with about 0.770 and 0.149 for Family64. These descriptive differences do not establish the reason for the score gain.

The L4 Actions job completed in 1m4s, including checkpoint publication. Teacher training took 9.08s. All 44 cloud files (61,080,691 bytes) were verified.

- [GitHub run 36279657630](https://github.com/pvd232/rico-rebuild/actions/runs/36279657630).
- Executed source commit: d65d1413d8443838def4e8548f2feffbd2a524a0.
- [Implementation](../../src/rico/experiments/direct_mil_concat_identity_ablation.py).
- [Predeclared protocol](../direct_mil_concat_identity_protocol_2026-09-26.md).
- ViperCloud revision: 893c1a9557b84db355b7cebf5c98be98884abc28aa2f00fe9bc5d9782291fbf1.
- Cloud prefix: experiments/direct_mil_concat_identity_ablation/36279657630-1/.
- Concatenated student checkpoint: experiments/direct_mil_concat_identity_ablation/36279657630-1/heads4_concat240/student.pt.
- Student SHA256: b5f70166824539532e4dd66b01b39847d548355f11499553c53874df14c3b564.
- [Cloud receipt](cloud_results.ref.json).

The run used the existing GitHub runner on mantra-rico-l4 after the local SSH route required Google reauthentication. No numerical training ran on the Mac. Frozen upstream representations retain the prior panel's FIT-training and cross-fitting limitations.
