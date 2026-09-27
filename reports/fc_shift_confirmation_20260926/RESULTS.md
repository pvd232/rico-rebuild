# F+C graph/shift comparison and seed confirmation

> **Current go-forward decision (2026-09-27):** The 0.58 target was reached: **equal original/FiLM spectral-G prediction blend, response gain 1.1, shift 1,000,000 (HOLD 0.5800509552)**. TUNE is diagnostic only. See [the authoritative decision](../DIRECT_MIL_GO_FORWARD.md). The panel selection below is historical.

Plain F+C with the original 176D student and shift penalty 1000 remains selected by TUNE. The best canonical HOLD is 0.57970461 with appended spectral G and shift10000, but that configuration lowers TUNE. The experiment does not establish a robust 0.58 result.

The selected F+C reference is pinned in ../../configs/frozen_direct_mil_fc_candidate_2026-09-26.json. This records a reproducible experimental reference; the original candidate remains unchanged. It does not claim that F+C has a confirmed HOLD advantage over the original Family64 teacher.

## Canonical four-way comparison

| Configuration | TUNE | HOLD | HOLD change vs F+C/1000 |
|---|---:|---:|---:|
| F+C, original student, shift1000 | 0.34968701 | 0.57756506 | +0.00000000 |
| F+C, original student, shift10000 | 0.34934582 | 0.57826165 | +0.00069659 |
| F+C, appended spectral G, shift1000 | 0.34807749 | 0.57917748 | +0.00161242 |
| F+C, appended spectral G, shift10000 | 0.34784338 | 0.57970461 | +0.00213955 |

The 10000 penalty improves HOLD by 0.00069659 for plain F+C and by 0.00052713 with spectral G. Both changes lower TUNE. The four-way winner is therefore the unchanged F+C/1000 baseline, and no distinct challenger advances to seed confirmation. The best HOLD is 0.00029539 below 0.58; rounding to three decimals would display 0.580, but it has not crossed 0.58.

## Three-seed F+C variability

Because baseline won the screen, the bounded follow-up trained only its two additional teacher/student pairs. Canonical seed 123460 was reused. This is a variability check of the retained configuration, not a multi-seed confirmation of the graph or shift challengers.

| Seed | TUNE | HOLD | Teacher selected epoch | Teacher FIT LOO correlation |
|---|---:|---:|---:|---:|
| 123460 | 0.34968701 | 0.57756506 | 15 | 0.73993701 |
| 123461 | 0.34929804 | 0.57293057 | 15 | 0.74125952 |
| 123462 | 0.34871387 | 0.57308874 | 10 | 0.73904735 |

Mean TUNE: **0.34923297**, sample SD 0.00048982. Mean HOLD: **0.57452812**, sample SD 0.00263125.

The canonical 0.577565 result is not representative of all three seeds: the other two are approximately 0.573. This weakens the earlier inference that the F+C change alone provides a stable improvement. Teacher and student randomness both varied here, so this experiment does not separate their contributions. The original candidate's earlier three-seed study varied only its student; comparing the two means is not a matched architecture test.

results.json retains the generic paired_candidate_minus_baseline field. Its zero differences and [0,0] interval are a self-comparison because candidate equals baseline; they provide no inferential evidence about improvement.

## Fixed implementation and selection

F+C identity conditioning is Family64 plus FIT-standardized predicted Control64, with response64, latent128, four attention heads, and at most192 FIT cells. Student input is original Family64+PPI112, with optional appended original spectral-PPI G in the canonical screen only. Unified-PPI G is absent. K=1 and the aligned training/inference scorer are fixed.

The cluster control predictor is unchanged. Shift regression retains its original observed-FIT-control20 to FIT-gene-shift training targets, unpenalized intercept, and predicted-cluster-derived control20 at inference. The screen changes only penalty1000 versus10000. It selects total gene-space TUNE Pearson delta.

Teacher training uses40 epochs and original FIT LOO checkpoint selection; student training uses16 epochs. Upstream representations, residuals, cell selection, memory and decoder stay frozen. Final TUNE selection was written before new HOLD scoring. HOLD has been repeatedly inspected and remains an exploratory development set.

All numbers use the original current-treated/current-controls population and the same immutable truth hash as this thread. No alternate-population 0.585 result is mixed into this table.

## Verification and saved artifacts

- Actions run: https://github.com/pvd232/rico-rebuild/actions/runs/36290638911 (success; L4 job2m12s).
- Executed source commit: `167c9b83d414403ab7f4ff954b53c2df9590d8ca`.
- Canonical baseline/graph scores and frozen F+C identity arrays replayed exactly.
- Independent process reloaded four teacher/student checkpoint pairs and six readouts, including serialized shift coefficients. All maximum prediction errors were0; canonical HOLD drift was0.
- Shift1000 reproduces the original shift predictions exactly; both beta matrices reproduce the existing ridge routine exactly.
- Scoring truth SHA256: `cab3e8d540bd9f7f17d32047de896fa4ebe00387efae98277b468995f41cad66`.
- ViperCloud revision: `2827527824bf6ac4baf07e119b35625c06b543683ac5d0c5cf374377e09ee341`.
- Cloud prefix: `experiments/direct_mil_fc_shift_confirmation/36290638911-1/`.
- All 98 cloud files verified by hash (231,367,043 bytes).
- Selected student SHA256: `117049d1d327937e49b78c27002b69ff3872e65e5e2d570c77dc2a36eaac1c9e`.
- Selected teacher SHA256: `3de3b9ea0dc9e1bf029c1a4f9fd7fcf4de52b0db938ec84643b0f97dc1665542`.
- Selected teacher-key SHA256: `9f7a60b36a3458412accdbbe91af7f78f6e960782ecb0cb9c57ec5924e0fc27a`.
- Shift-model archive SHA256: `36ede922a3ae3b177c0f8e22bbc6cbc30122d00945383d358e16d33099b3b527`.

Exact results: results.json. Screen decision: screen_tune_freeze.json. Final decision: tune_freeze.json. Checkpoints: model_manifest.json. Persistence: cloud_results.ref.json. Independent replay: runner_verification.json.
