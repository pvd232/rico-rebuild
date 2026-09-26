# Attention-head and teacher-identity ablation — September 26, 2026

All eight arms completed on mantra-rico-l4. None improved HOLD over the exactly reproduced four-head Family64 baseline in this single matched seed. Every alternative improved TUNE while lowering HOLD. No candidate was promoted.

The largest TUNE gain was KNN–PPI–GNN + GenePT64 conditioning (+0.002922), with HOLD down 0.000726. Two heads won the head-count panel on TUNE (+0.000405), with HOLD down 0.001313. All paired HOLD confidence intervals include zero; this screen does not establish that four heads are optimal or that any alternative is reliably worse.

## Scores

PD is the existing canonical perturbation score; higher is better. Differences are absolute score differences. The overall and descriptor winner was heads4_graph_genept64; the head-count winner was heads2_family64. These choices were written to tune_freeze.json before opening HOLD scoring truth.

| Teacher identity / heads | TUNE PD | Δ TUNE | HOLD PD | Δ HOLD | 95% paired HOLD Δ interval |
|---|---:|---:|---:|---:|---|
| Family64 / 4 heads (baseline) | 0.347989 | +0.000000 | 0.574751 | +0.000000 | [+0.000000, +0.000000] |
| Family64 / 1 head | 0.348215 | +0.000227 | 0.573860 | -0.000892 | [-0.001982, +0.000296] |
| Family64 / 2 heads | 0.348394 | +0.000405 | 0.573439 | -0.001313 | [-0.002995, +0.000255] |
| Family64 / 8 heads | 0.348327 | +0.000338 | 0.574483 | -0.000269 | [-0.001415, +0.000972] |
| Control64 / 4 heads | 0.348987 | +0.000998 | 0.574246 | -0.000505 | [-0.003759, +0.002767] |
| PPI112 / 4 heads | 0.348968 | +0.000980 | 0.573489 | -0.001262 | [-0.005780, +0.003216] |
| KNN–PPI–GNN + GenePT64 / 4 heads | 0.350911 | +0.002922 | 0.574026 | -0.000726 | [-0.004632, +0.003372] |
| No teacher identity / 4 heads | 0.348190 | +0.000202 | 0.572106 | -0.002645 | [-0.006028, +0.000646] |

Intervals use 2,000 paired perturbation bootstrap resamples on 273 HOLD perturbations. They condition on this one training seed and do not cover seed variation, repeated model selection, or upstream selection uncertainty. TUNE contains 357 perturbations; FIT contains 1,427.

## What changed

Two one-factor panels were run: head counts 1/2/4/8 with Family64, and four heads with alternative teacher identity descriptors. Each arm retains the original per-cell SVD64 response input, up to 192 observed FIT response cells, the 64→256→128 response encoder, additive identity embedding, attention residual/LayerNorm, and MIL pooling. This panel does not combine these changes with the earlier 210D/5K response-input experiments.

With width fixed at 128, 1/2/4/8 heads use 128/64/32/16 coordinates per head. Each head has its own cell-to-cell attention distribution. Q/K/V and output projection parameter counts stay fixed; more heads partition the projected representation into more, narrower attention subspaces. All projection tensors and all other common initial weights were exactly identical across head-count arms. Four heads are a design choice tested here, not a biological constraint.

Identity conditioning is an MLP D→256→128 whose output is added to every response cell of the perturbation before self-attention. The alternatives were:

| Descriptor | Exact source / handling |
|---|---|
| Family64 | Frozen response-supervised Family64, exact baseline scaling. |
| Control64 | Predicted 64-cluster probability vector from cluster_probability_fit/tune/hold; FIT values are in-sample predictions. FIT column standardization. |
| PPI112 | Exact corrected PPI-union PCA112 interaction embedding from the last 112 coordinates of the frozen 176D student descriptor; original scaling retained. |
| KNN–PPI–GNN + GenePT64 | Actual learned root state appended by the saved graph_text model before its student; extracted with a forward hook, frozen, then FIT column standardized. |
| No identity | Entire teacher identity embedding contribution, including its bias, set to zero. Inactive parameters retained. |

The graph descriptor uses the saved TUNE-selected graph_text checkpoint from run 36151406822, SHA256 83ff7d313f91ab03a0449ac84c564089006cc291520dc4b5f7718205f01e3049. Its original TUNE and HOLD coefficient predictions replayed with zero error. FIT root responses are excluded from every occurrence in the root ego graph and its KNN seeds; other FIT responses serve as anchors. No observed TUNE/HOLD response labels initialize graph seeds. Upstream Family64, Control64, and graph components are FIT-trained and are not fully cross-fitted.

Only teacher conditioning changed. The student still uses the original 176D Family64+PPI112 input; the final Family64 auxiliary retrieval cosine also remains. Thus the no-identity arm removes identity from the teacher input, not from the entire predictor.

## Matched training and verification

Seed 123460 was fixed. All teachers ran the original 40-epoch budget with the same batches, AdamW settings, and objective. Checkpoints were selected using the original FIT leave-one-out coefficient-correlation rule at epochs 1/5/10/…/40. Students were retrained for exactly 16 epochs with identical initialization and batches, aligned distillation, raw FIT coefficient memory, and unchanged retrieval scorer, control shift, and gene decoder.

| Arm | Teacher FIT LOO correlation | Selected teacher epoch | Teacher parameters | Teacher seconds |
|---|---:|---:|---:|---:|
| Family64 / 4 heads (baseline) | 0.738917 | 25 | 269,778 | 9.85 |
| Family64 / 1 head | 0.739173 | 30 | 269,778 | 7.98 |
| Family64 / 2 heads | 0.739341 | 35 | 269,778 | 8.61 |
| Family64 / 8 heads | 0.739064 | 30 | 269,778 | 13.45 |
| Control64 / 4 heads | 0.737797 | 10 | 269,778 | 14.27 |
| PPI112 / 4 heads | 0.714939 | 35 | 282,066 | 13.77 |
| KNN–PPI–GNN + GenePT64 / 4 heads | 0.732029 | 10 | 269,778 | 14.13 |
| No teacher identity / 4 heads | 0.744430 | 10 | 269,778 | 13.76 |

PPI112 adds 12,288 parameters solely through the wider first identity projection. Common weights and biases remain matched. Timing is descriptive because another authorized workload could share the L4.

Removing teacher identity improved its own FIT LOO correlation from 0.738917 to 0.744430, yet gave the largest downstream HOLD drop. This is evidence that this teacher FIT metric alone does not rank downstream student performance in this panel; it does not identify the cause.

The freshly trained baseline reproduced the pinned teacher keys exactly and reproduced TUNE 0.34798872555138527 and HOLD 0.574751385138619. Every saved teacher and student checkpoint was reloaded: maximum key, query, coefficient, and gene-prediction error was zero. Frozen input hashes, perturbation ordering, and graph source hashes were checked.

## Attention diagnostic

These diagnostics use the first 16 fixed FIT bags at the selected teacher checkpoint. Entropy is divided by log(number of valid cells), so 1 indicates uniform attention. Head-pattern similarity is the mean off-diagonal cosine between flattened, valid-cell attention matrices. This is descriptive and was not used for selection.

| Four-head teacher identity | Mean normalized attention entropy | Mean head-pattern cosine |
|---|---:|---:|
| Family64 / 4 heads (baseline) | 0.770 | 0.149 |
| Control64 / 4 heads | 0.967 | 0.743 |
| PPI112 / 4 heads | 0.461 | 0.047 |
| KNN–PPI–GNN + GenePT64 / 4 heads | 0.953 | 0.653 |
| No teacher identity / 4 heads | 0.979 | 0.828 |

Control64 and graph+GenePT produced broader attention and more similar heads than Family64; PPI112 produced more concentrated attention. The baseline four heads were not identical (pattern cosine 0.149). These changes show that the conditioning affects attention, but the small FIT diagnostic cannot establish biological specialization or generalization.

## Reproduction and records

- Executed implementation commit: 9da8041713b879542ae504b3ecc86a6d6150ff28.
- Base candidate source: 95187fabb09db342ab848f5c9c77c2a9c8eb4f2a.
- Implementation: [direct_mil_head_identity_ablation.py](../../src/rico/experiments/direct_mil_head_identity_ablation.py).
- Predeclared protocol: [direct_mil_head_identity_protocol_2026-09-26.md](../direct_mil_head_identity_protocol_2026-09-26.md).
- Full precision scores: [results.json](results.json); selection receipt: [tune_freeze.json](tune_freeze.json).
- Input lineage: [input_manifest.json](input_manifest.json) and [descriptor_manifest.json](descriptor_manifest.json).
- Replay checks: [runner_verification.json](runner_verification.json).
- Execution host: mantra-rico-l4, direct SSH; this panel was not a new GitHub Actions run.
- ViperCloud revision: 6af5213764672338e46fdc12e7e67f21b7651d6b46508c8a7c5f5056d98be9e7.
- Cloud artifact prefix: experiments/direct_mil_head_identity_ablation/20260926-r1/.
- Cloud receipt: [cloud_results.ref.json](cloud_results.ref.json); 91 files / 224,093,709 bytes, all verified.

Cloud artifacts include all eight teacher/student checkpoints, keys, TUNE/HOLD predictions, descriptor arrays and transforms, source copies, and the original graph checkpoint. The baseline freeze was not modified.

One seed and one-factor comparisons are sufficient for this bounded screen, but do not establish robust differences or interaction effects between head count, identity descriptor, and response-input dimension.
