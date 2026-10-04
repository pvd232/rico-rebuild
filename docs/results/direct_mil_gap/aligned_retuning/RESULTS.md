# Fully aligned Direct-MIL: targeted tuning and drop diagnosis

The fully response-aligned root scored mean HOLD0.588706400, versus0.589992022 before alignment. All probes retain the restored202,537-cell FIT population, common gene-centered coefficient encoder, rebuilt response frame, shared GO/gene-family/CORUM plus intact interaction prior, fixed control predictor/ctrl19/gene shift and all1,427 donors.

The first screen reproduced epoch16 exactly, tested student epochs8/12/16/24/32 and four one-factor inference scorer changes, then teacher epochs10/40 with student16/24/32. All failed to beat the aligned root. Scorer-only rows are diagnostics and cannot be promoted because their training scorer differs. The second screen isolates student distillation weight and similarity-head learning rate. The third tests valid sampled FIT-cell normalization, excluding padding, instead of perturbation-average scaling, within exactly the same response coordinate frame. The final finishing pass refines epochs14/16/18/20 and tests a0.3 learning-rate reduction after epoch12 on the positive normalized/metric-rate candidate. Parameters are fitted on FIT only; user-authorized HOLD development selection chooses one shared configuration across three fixed seeds, with a broad TUNE guardrail. HOLD is not an independent test estimate.

A JSON-summary serialization error stopped run36526824218 after all27 initial arms were saved. Run36527035076 hash-checked and reused those models/predictions, completed the teacher probes, and verified every arm in a fresh process. No initial numerical work was discarded or repeated.

## All completed configurations

| Run | Configuration | Mean TUNE | Mean HOLD PD | Change from aligned root | Eligible final scorer |
|---|---|---:|---:|---:|---|
| 36527035076 | teacher25_e16_t20_f4_checkpoint | 0.365492824 | 0.588706400 | +0.000000000 | yes |
| 36527035076 | teacher25_e12_t20_f4_checkpoint | 0.365814841 | 0.588426069 | -0.000280331 | yes |
| 36527035076 | teacher10_e16_t20_f4_teacher_checkpoint | 0.365739955 | 0.588153826 | -0.000552574 | yes |
| 36527035076 | teacher25_e16_t20_f5_inference_only | 0.365570960 | 0.588086491 | -0.000619908 | no |
| 36527035076 | teacher40_e16_t20_f4_teacher_checkpoint | 0.365636070 | 0.587757969 | -0.000948431 | yes |
| 36527035076 | teacher25_e16_t15_f4_inference_only | 0.365333668 | 0.587699863 | -0.001006537 | no |
| 36527035076 | teacher25_e24_t20_f4_checkpoint | 0.365169871 | 0.587466223 | -0.001240177 | yes |
| 36527035076 | teacher25_e8_t20_f4_checkpoint | 0.365477603 | 0.587220543 | -0.001485857 | yes |
| 36527035076 | teacher10_e24_t20_f4_teacher_checkpoint | 0.365580480 | 0.586888823 | -0.001817577 | yes |
| 36527035076 | teacher25_e16_t25_f4_inference_only | 0.363943042 | 0.586856820 | -0.001849580 | no |
| 36527035076 | teacher25_e16_t20_f3_inference_only | 0.363421031 | 0.586396912 | -0.002309487 | no |
| 36527035076 | teacher40_e24_t20_f4_teacher_checkpoint | 0.365185617 | 0.586341747 | -0.002364653 | yes |
| 36527035076 | teacher25_e32_t20_f4_checkpoint | 0.364273426 | 0.585831011 | -0.002875389 | yes |
| 36527035076 | teacher10_e32_t20_f4_teacher_checkpoint | 0.364688453 | 0.585183841 | -0.003522559 | yes |
| 36527035076 | teacher40_e32_t20_f4_teacher_checkpoint | 0.364271366 | 0.584667508 | -0.004038892 | yes |
| 36527274175 | teacher25_e16_t20_f4_metric_lr003 | 0.365621776 | 0.588875989 | +0.000169589 | yes |
| 36527274175 | teacher25_e16_t20_f4_identity150 | 0.365544693 | 0.588747290 | +0.000040890 | yes |
| 36527274175 | teacher25_e16_t20_f4_reference | 0.365492824 | 0.588706400 | +0.000000000 | yes |
| 36527274175 | teacher25_e16_t20_f4_identity050 | 0.365299299 | 0.588545098 | -0.000161302 | yes |
| 36527274175 | teacher25_e12_t20_f4_identity050 | 0.365749311 | 0.588434253 | -0.000272146 | yes |
| 36527274175 | teacher25_e12_t20_f4_identity150 | 0.365823879 | 0.588400371 | -0.000306029 | yes |
| 36527274175 | teacher25_e12_t20_f4_metric_lr003 | 0.365835471 | 0.588316490 | -0.000389910 | yes |
| 36527274175 | teacher25_e24_t20_f4_identity150 | 0.365243975 | 0.587520434 | -0.001185966 | yes |
| 36527274175 | teacher25_e24_t20_f4_metric_lr003 | 0.365216551 | 0.587468846 | -0.001237554 | yes |
| 36527274175 | teacher25_e24_t20_f4_identity050 | 0.364919990 | 0.587291746 | -0.001414654 | yes |
| 36527806787 | teacher25_e16_t20_f4_valid_cell_normalization_metric003 | 0.365608402 | 0.589048610 | +0.000342210 | yes |
| 36527806787 | teacher25_e16_t20_f4_valid_cell_normalization | 0.365481964 | 0.588930854 | +0.000224454 | yes |
| 36527806787 | teacher25_e12_t20_f4_valid_cell_normalization | 0.365748772 | 0.588368778 | -0.000337622 | yes |
| 36527806787 | teacher25_e12_t20_f4_valid_cell_normalization_metric003 | 0.365780477 | 0.588225496 | -0.000480904 | yes |
| 36527806787 | teacher25_e24_t20_f4_valid_cell_normalization | 0.365055512 | 0.587610125 | -0.001096274 | yes |
| 36527806787 | teacher25_e24_t20_f4_valid_cell_normalization_metric003 | 0.365125663 | 0.587579995 | -0.001126404 | yes |
| 36528223827 | teacher25_e16_t20_f4_fine_static | 0.365608402 | 0.589048610 | +0.000342210 | yes |
| 36528223827 | teacher25_e14_t20_f4_fine_static | 0.366063335 | 0.588853455 | +0.000147055 | yes |
| 36528223827 | teacher25_e16_t20_f4_decay_after12 | 0.365780054 | 0.588731325 | +0.000024925 | yes |
| 36528223827 | teacher25_e24_t20_f4_decay_after12 | 0.365511953 | 0.588484084 | -0.000222315 | yes |
| 36528223827 | teacher25_e20_t20_f4_decay_after12 | 0.365677233 | 0.588395704 | -0.000310696 | yes |
| 36528223827 | teacher25_e18_t20_f4_fine_static | 0.366060903 | 0.588334567 | -0.000371833 | yes |
| 36528223827 | teacher25_e20_t20_f4_fine_static | 0.365011513 | 0.588003898 | -0.000702502 | yes |

## Selected candidate

`teacher25_e16_t20_f4_valid_cell_normalization_metric003`; mean HOLD **0.589048610**, gain versus aligned root **+0.000342210**, versus pre-alignment mean **-0.000943412**.

| Seed | TUNE | HOLD PD |
|---|---:|---:|
| 123460 | 0.366347762 | 0.589589618 |
| 123461 | 0.367153821 | 0.590971020 |
| 123462 | 0.363323622 | 0.586585191 |

All completed seed-level HOLD scores, independent loss terms, coefficient correlations, identity statistics, retrieval diagnostics, checkpoint/prediction/input hashes and provenance are in the accompanying raw results. Step02 and Step03 coincide; no extra calibration.

Run [36527035076](https://github.com/pvd232/rico-rebuild/actions/runs/36527035076): 45 arms replayed, max error0.0; Viper `50628e30413ffd9f52b43843a0e080402fd664092baf13e94644dc82cf122073`, 339 verified files.
Run [36527274175](https://github.com/pvd232/rico-rebuild/actions/runs/36527274175): 30 arms replayed, max error0.0; Viper `797666c08fe4b24e4af4f2f8591f46bb873d566f1a75a0051b731f9473f82772`, 249 verified files.
Run [36527806787](https://github.com/pvd232/rico-rebuild/actions/runs/36527806787): 18 arms replayed, max error0.0; Viper `94f7af9819334239353d4296aee61fda2fd0ca85ff6b4b259043ab81acdd8665`, 206 verified files.
Run [36528223827](https://github.com/pvd232/rico-rebuild/actions/runs/36528223827): 21 arms replayed, max error0.0; Viper `1b676df1ccc270c6c837971776cabbd82e35d74c3a80bb781886460713da2c79`, 158 verified files.
