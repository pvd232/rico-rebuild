# Single-PPI finishing sweep

Selected `residual 025_e16_t0p25_f4p5` from Actions run 36377337958. Canonical HOLD **0.589434833**; three-seed mean HOLD **0.588506627**. Canonical 0.59 target met: **False**; mean 0.59 target met: **False**.

One PPI identity, the teacher keys, all 1427 FIT donor values, response basis/decoder, cluster control predictor, ctrl19 and gene shift stayed fixed. No old student predictions were training targets. Every trained student started from the same deterministic random initializer with its verified affine coordinate correction. No numerical experiment ran on the local machine.

[Frozen candidate](../../../archive/configs/frozen_direct_mil_single_ppi_finishing_candidate_2026-09-28.json) · [Every completed arm](ppi_dedup/ALL_ARMS.md) · [Original deduplication report](PPI_DEDUPLICATION.md)

| Seed | Previous clean HOLD | New TUNE | New Step02 HOLD | New Step03 HOLD | Paired Δ HOLD |
|---|---:|---:|---:|---:|---:|
| 123460 | 0.589385618 | 0.366690491 | 0.589434833 | 0.589434833 | +0.000049215 |
| 123461 | 0.587946384 | 0.366145766 | 0.588685183 | 0.588685183 | +0.000738799 |
| 123462 | 0.587335756 | 0.363625209 | 0.587399864 | 0.587399864 | +0.000064108 |
| Mean | 0.588222586 | 0.365487155 | 0.588506627 | 0.588506627 | +0.000284041 |

## Measured incremental gains

Reducing inference family weight from 5 to 4.5 at T0.25 added **+0.000102616 mean HOLD**. Then reducing the residual-column update rate to 0.25x added **+0.000181424 mean HOLD** at the same scorer and epoch 16. Together these recover **+0.000284041** versus the previous clean candidate. Most of the optimizer gain is in seed123461; the other two seeds improve only slightly. This is not evidence of a large, uniform effect.

The best canonical-only number anywhere in the sweep was **0.589505869** at the original student with T0.225/family4.5; its three-seed mean is 0.588255911. It was not selected over the stronger-mean recipe. No evaluated individual arm or three-seed mean reached 0.59. The selected candidate remains0.000565167 below the canonical target and 0.001493373 below the mean target.

Weight averaging14/16/18 with the slower residual updates essentially tied epoch 16 on mean HOLD (0.588506408 vs0.588506627). It adds no meaningful gain; the final pin retains the unaveraged epoch 16 student. These 114 arm/seed evaluations include checkpoint and scorer counterfactuals, not 114 independently specified training experiments.

## What was tested

The first pass evaluated eight inference scorer settings across all three archived students, then canonical one-factor changes to training/inference alignment, teacher-loss weight 0.75/1.25, correlation-loss weight 0.35 and learning rate 0.00075, alongside nearby checkpoints. These training changes were flat or negative and were not expanded. Finer scorer settings provided only a small gain.

The second pass varied only the effective AdamW update rate of the student first-layer residual 112 columns (0.25x and 4x), with the predictive 64 columns and all other parameters unchanged. This tests optimization sensitivity after the coordinate change, not a new descriptor or source. It is not claimed to make AdamW fully invariant to arbitrary affine transformations. All three seeds were trained for each recipe; epochs 14–18 and equal checkpoint-weight averages 14/16/18 and 15/16/17 were evaluated. Each average is one saved student, not an ensemble of predictions.

Baseline epoch 16 parameters reproduced the archived state exactly: canonical in the first pass and all three seeds in the second. Every completed arm replayed exactly through the standalone serving module.

## Every three-seed configuration

| Run | Configuration | Mean TUNE | Canonical HOLD | Mean HOLD | Mean Δ vs previous clean |
|---|---|---:|---:|---:|---:|
| 36376680880 | baseline_e16_t0p225_f4p5 | 0.365737059 | 0.589505869 | 0.588255911 | +0.000033325 |
| 36376680880 | baseline_e16_t0p25_f4p5 | 0.365382523 | 0.589422364 | 0.588325202 | +0.000102616 |
| 36376680880 | baseline_e16_t0p25_f5 | 0.365792633 | 0.589385618 | 0.588222586 | +0.000000000 |
| 36376680880 | baseline_e16_t0p275_f4p5 | 0.364882826 | 0.589076520 | 0.588086932 | -0.000135654 |
| 36376680880 | baseline_e16_t0p275_f5 | 0.365490262 | 0.589327705 | 0.588285357 | +0.000062771 |
| 36376680880 | baseline_e16_t0p2_f4 | 0.365454979 | 0.589184087 | 0.587834175 | -0.000388411 |
| 36376680880 | baseline_e16_t0p2_f4p5 | 0.365860779 | 0.589209814 | 0.587741231 | -0.000481355 |
| 36376680880 | baseline_e16_t0p3_f4p5 | 0.364295464 | 0.588549732 | 0.587637029 | -0.000585557 |
| 36377337958 | baseline_e14_t0p25_f4p5 | 0.365847108 | 0.588097520 | 0.588055768 | -0.000166818 |
| 36377337958 | baseline_e15_t0p25_f4p5 | 0.365447289 | 0.588656973 | 0.587789556 | -0.000433030 |
| 36377337958 | baseline_e16_t0p25_f4p5 | 0.365382523 | 0.589422364 | 0.588325202 | +0.000102616 |
| 36377337958 | baseline_e17_t0p25_f4p5 | 0.365549922 | 0.587662681 | 0.588205475 | -0.000017111 |
| 36377337958 | baseline_e18_t0p25_f4p5 | 0.365884789 | 0.587881811 | 0.587912503 | -0.000310083 |
| 36377337958 | baseline_swa14_16_18_t0p25_f4p5 | 0.365879419 | 0.588630723 | 0.588237663 | +0.000015077 |
| 36377337958 | baseline_swa15_16_17_t0p25_f4p5 | 0.365611067 | 0.588609355 | 0.588206268 | -0.000016318 |
| 36377337958 | residual025_e14_t0p25_f4p5 | 0.365787508 | 0.587868264 | 0.588275329 | +0.000052744 |
| 36377337958 | residual025_e15_t0p25_f4p5 | 0.365406045 | 0.588389965 | 0.587869628 | -0.000352958 |
| 36377337958 | residual025_e16_t0p25_f4p5 | 0.365487155 | 0.589434833 | 0.588506627 | +0.000284041 |
| 36377337958 | residual025_e17_t0p25_f4p5 | 0.365527347 | 0.588034566 | 0.588477871 | +0.000255285 |
| 36377337958 | residual025_e18_t0p25_f4p5 | 0.365920803 | 0.588023694 | 0.588307355 | +0.000084769 |
| 36377337958 | residual025_swa14_16_18_t0p25_f4p5 | 0.365907839 | 0.588591077 | 0.588506408 | +0.000283822 |
| 36377337958 | residual025_swa15_16_17_t0p25_f4p5 | 0.365623185 | 0.588635623 | 0.588382379 | +0.000159793 |
| 36377337958 | residual4_e14_t0p25_f4p5 | 0.365446664 | 0.587093300 | 0.586471620 | -0.001750965 |
| 36377337958 | residual4_e15_t0p25_f4p5 | 0.364991907 | 0.587323217 | 0.586800852 | -0.001421734 |
| 36377337958 | residual4_e16_t0p25_f4p5 | 0.364830942 | 0.588318062 | 0.586867999 | -0.001354587 |
| 36377337958 | residual4_e17_t0p25_f4p5 | 0.364988577 | 0.586817617 | 0.586793930 | -0.001428655 |
| 36377337958 | residual4_e18_t0p25_f4p5 | 0.365229764 | 0.587434839 | 0.586368447 | -0.001854139 |
| 36377337958 | residual4_swa14_16_18_t0p25_f4p5 | 0.365304910 | 0.587780689 | 0.586709800 | -0.001512786 |
| 36377337958 | residual4_swa15_16_17_t0p25_f4p5 | 0.365071963 | 0.587572794 | 0.586941855 | -0.001280730 |

## Canonical-only training probes

These are screen results at fixed inference T0.25/family5, not three-seed means. The baseline epoch 16 retraining is exactly equal to its frozen control. Every completed epoch remains in the consolidated table.

| Recipe | Best screened epoch by HOLD | TUNE | HOLD | Δ vs previous canonical |
|---|---:|---:|---:|---:|
| aligned | 16 | 0.366598609 | 0.589054737 | -0.000330881 |
| baseline (exact epoch16 control) | 16 | 0.366699605 | 0.589385618 | +0.000000000 |
| corr035 | 16 | 0.366312266 | 0.588988548 | -0.000397070 |
| lr075 | 16 | 0.366756622 | 0.589397524 | +0.000011906 |
| teacher075 | 16 | 0.366660888 | 0.589381538 | -0.000004081 |
| teacher125 | 16 | 0.366714216 | 0.589389387 | +0.000003769 |

## Selected diagnostics

Similarity statistics describe the learned 64-D similarity output; student-query statistics describe the 128-D retrieval query. Privileged TUNE teacher embeddings are not used, so teacher alignment there is null rather than a fabricated zero. All training losses are recorded independently in the receipts.

| Diagnostic | 123460 | 123461 | 123462 |
|---|---:|---:|---:|
| FIT coefficient correlation | 0.693368650 | 0.692309745 | 0.693938992 |
| TUNE coefficient correlation | 0.619425158 | 0.619367297 | 0.614263125 |
| FIT teacher alignment | 0.813502848 | 0.811355889 | 0.810737848 |
| FIT similarity stable rank | 22.708395004 | 22.805940628 | 22.772062302 |
| FIT similarity mean pair cosine | 0.009529796 | 0.009318642 | 0.009352311 |
| FIT query stable rank | 7.624136448 | 7.043932438 | 8.230150223 |
| FIT query mean pair cosine | 0.149774507 | 0.154221341 | 0.150532037 |
| HOLD query-only PD | 0.520195177 | 0.520757963 | 0.518354656 |
| HOLD effective donors, entropy | 258.542816162 | 264.621398926 | 264.940521240 |
| HOLD effective donors, Simpson | 100.760986328 | 103.840461731 | 104.513481140 |
| HOLD entropy | 4.987922668 | 5.007515430 | 4.997206211 |
| HOLD top1 mass | 0.090787262 | 0.089680962 | 0.092058562 |
| HOLD top10 mass | 0.400386035 | 0.397267371 | 0.398602575 |
| HOLD family logit std | 0.739175737 | 0.737685502 | 0.735872865 |
| HOLD response logit std | 0.815665424 | 0.813409150 | 0.811641216 |

## Provenance and split contract

| Actions / receipts | Executed source | Viper revision | Rows | Verified files |
|---|---|---|---:|---:|
| [36376680880](https://github.com/pvd232/rico-rebuild/actions/runs/36376680880) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36376680880-1) | `a21421c23d94b77a67360b050d1ea53a86da237b` | `c6e7d161b0e3a96140057ef38e62ca4dc17cef80ea0ff5b2c52eefc6281edf3a` | 51 | 316 |
| [36377337958](https://github.com/pvd232/rico-rebuild/actions/runs/36377337958) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36377337958-1) | `9d4f7ddb860590a8b0288e36e91d0a0447e5f6d2` | `b36633f15bd108cbda4f1653be5f45864477482b09b1bc655e14f84fb73b1272` | 63 | 402 |

All parameter fits use FIT only; TUNE and HOLD do not supply gradients or regression targets. No FIT+TUNE refit. Prior HOLD evaluations guide development selection by explicit user authorization. Each new arm’s predictions are frozen before its own HOLD scoring. Step02 and Step03 HOLD are equal because no new readout layer is added.

Selected training scorer: T=0.2, family=4.0; inference scorer: T=0.25, family=4.5. The mismatch is explicit. Fresh-process maximum absolute prediction error is 0.0. Both previous pins remain unchanged.
