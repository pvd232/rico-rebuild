# PPI deduplication around the shared Family64 candidate

Work in progress. Numerical experiments run only through GitHub Actions on the NVIDIA L4.

## Question and fixed reference

Can one physical-PPI input preserve the current shared identity candidate’s performance? The immutable root is `e20_t20_f4`, run 36365010576: canonical HOLD 0.590445924453, three-seed mean HOLD 0.587622034303, mean TUNE 0.364306066481. The canonical result already reached 0.59; the mean did not.

FIT alone fits parameters. The user explicitly authorized HOLD-guided development selection. HOLD therefore is not an independent test estimate. No FIT+TUNE refit. Cluster controls, ctrl19, gene shift, response210 basis/targets/values and decoder are fixed. The teacher retains the original privileged FIT cell/response preprocessing, while each eligible arm freshly fits its biological conditioning from the same identity used by the student and similarity.

## What was duplicated

The root used physical PPI through spectral128 inside Family64, the mixed PPI/Joung source256 inside Family64, and the separate physical-PPI PCA112 student append. Removing only the append is incomplete.

Eligible replacement identities use gene-family annotations, CORUM, and one physical-PPI representation. These are hash-pinned materialized source arrays from the verified modern input lineage, not fresh downloads in this tranche. Old Family64 predictions, teacher keys and student predictions are not fitting targets for the new identity. FIT response64 targets provide supervision. CORUM and gene-family biological overlap remains; this is deduplication of repeated physical-PPI inputs, not a claim that biological concepts are disjoint. Control-state features are outside this intervention.

## First screen

Source `2fa679dbb228e92146734026985b05cfd2cb2570`; Actions run [36367284609](https://github.com/pvd232/rico-rebuild/actions/runs/36367284609). Viper `f2d321fc9f5a8fedcf51cdcd090817b267f18fcd1defb9c1c935b765cc7ce264`; all 138 files / 782,527,434 bytes verified. Frozen root replay, reconstructed source fusion, new teacher keys and all 12 predictions passed exact fresh-process replay.

- `drop_append_diagnostic`: delete PPI112, retain both PPI paths inside the original rebuilt Family64. Incomplete deduplication, excluded from production selection.
- `spectral_family64`: gene-family + spectral PPI + CORUM, response-supervised ridge64. One shared64 input to all consumers.
- `physical_family64`: gene-family + physical-PPI PCA112 + CORUM, response-supervised ridge64. One shared64 input to all consumers.
- `split_identity176`: PPI-free gene-family/CORUM ridge64 concatenated with physical PPI112. The entire176 is shared by all consumers.

All four train students at fixed epochs8/16/20; eligible arms train their own teacher at epoch25. Temperature0.2, family weight4, all1427 donors.

| Arm | Epoch | TUNE PD | HOLD PD | Change vs root | PPI deduplicated |
|---|---:|---:|---:|---:|---|
| drop_append_diagnostic | 8 | 0.359989005 | 0.582734885 | -0.007711040 | no |
| drop_append_diagnostic | 16 | 0.359721727 | 0.582612370 | -0.007833554 | no |
| drop_append_diagnostic | 20 | 0.359908142 | 0.582246076 | -0.008199849 | no |
| spectral_family64 | 8 | 0.358621671 | 0.581605334 | -0.008840591 | yes |
| spectral_family64 | 16 | 0.358448401 | 0.581389292 | -0.009056633 | yes |
| spectral_family64 | 20 | 0.358584083 | 0.580857212 | -0.009588712 | yes |
| physical_family64 | 8 | 0.363172876 | 0.584850991 | -0.005594933 | yes |
| physical_family64 | 16 | 0.362472229 | 0.584439560 | -0.006006364 | yes |
| physical_family64 | 20 | 0.362323437 | 0.584753984 | -0.005691941 | yes |
| split_identity176 | 8 | 0.353816171 | 0.572123601 | -0.018322323 | yes |
| split_identity176 | 16 | 0.355906825 | 0.575523023 | -0.014922902 | yes |
| split_identity176 | 20 | 0.355878532 | 0.575688640 | -0.014757284 | yes |

The best eligible first-screen arm is physical_family64 at epoch8 (HOLD0.584850991). Dropping the student append loses useful information. A scale mismatch makes the unbalanced common176 concatenation hard to interpret: PPI dominates its norm and cosine. The follow-up retains only FIT-orthogonal residual PPI information alongside the response-predictive64 and controls the residual scale. A separate arm learns three source penalties from FIT-only fixed-design ridge leave-one-out prediction.

## FIT-orthogonal residual and learned fusion screen

Source `20049add15846d33353d8bbac8b27914c8bc7a7b`; Actions run [36368005941](https://github.com/pvd232/rico-rebuild/actions/runs/36368005941). Viper `70f26db2f8dac2d9609ba995a5428e39baf99278825561b21fec3c7b377cd6d7`; all122 files /698,535,065 bytes verified. Every identity, teacher and all9 student predictions replayed exactly.

The residual is physicalPPI112 minus its FIT least-squares projection on [physical_family64, intercept]. FIT cross covariance is below7e-15;65.97% of centered PPI energy remains. This is a linear orthogonality statement on FIT, not statistical independence or guaranteed orthogonality out of sample. A single global FIT residual RMS preserves relative coordinate variance. Predictive64 and scaled residual112 form one saved common176 identity. Teacher initialization preserves its random64-query core and all cell-tower tensors; new query columns start zero and are learned. No old trained outputs are fitting targets.

The independent learned-fusion arm learns three ridge penalties with fixed-design FIT leave-one-out error. An independent direct refit on three excluded FIT rows agrees within9e-17. Source scaling and response basis remain fitted on all FIT; this is not full upstream cross-fitting. Learned penalties were gene_family5730.72, physical_PPI1595.35, CORUM2999.51. This objective improved FIT LOO error but harmed both TUNE and HOLD downstream, so that branch is closed.

| Arm | Epoch | TUNE PD | HOLD PD | Change vs root |
|---|---:|---:|---:|---:|
| physical_loo64 | 8 | 0.353732962 | 0.579131593 | -0.011314331 |
| physical_loo64 | 16 | 0.351833710 | 0.576851851 | -0.013594073 |
| physical_loo64 | 20 | 0.352116527 | 0.576664404 | -0.013781521 |
| physical_residual176_025 | 8 | 0.364354264 | 0.585009119 | -0.005436806 |
| physical_residual176_025 | 16 | 0.361897550 | 0.584756335 | -0.005689589 |
| physical_residual176_025 | 20 | 0.360823950 | 0.584775933 | -0.005669991 |
| physical_residual176_050 | 8 | 0.363548947 | 0.583855922 | -0.006590003 |
| physical_residual176_050 | 16 | 0.360778027 | 0.583429189 | -0.007016736 |
| physical_residual176_050 | 20 | 0.359714000 | 0.583078767 | -0.007367157 |

The residual0.25 arm at epoch8 improves only slightly over physical_family64 (HOLD0.585009119 vs0.584850991). The next screen decouples similarity-head scaling from the information made available to the student, while all consumers continue to receive the same common176 identity.
