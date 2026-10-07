# PPI deduplication around the shared Family64 candidate

## Finishing sweep completed

The subsequent 114 evaluations are documented in [PPI_FINISHING_SWEEP.md](PPI_FINISHING_SWEEP.md). The selected finishing candidate reaches canonical HOLD **0.589434833** and three-seed mean **0.588506627**, compared with 0.589385618 /0.588222586 at the start. [Updated frozen candidate](../../../archive/configs/frozen_direct_mil_single_ppi_finishing_candidate_2026-09-28.json). The original deduplicated pin and its results below are preserved.

## Frozen outcome

**PPI has one entry point in the perturbation identity. The selected single-student candidate reaches 0.589385618 canonical HOLD, short of 0.59 by 0.000614382.** Its three-seed mean is 0.588222586, a paired improvement of +0.000600552. The canonical result regresses by 0.001060306 from the starting stack. Both facts matter; this did not achieve the requested0.59 threshold.

The selected recipe is `full_basis_learned_e16_t25_f5`. Student, teacher biological query and learned similarity head receive the identical 176-D identity. The teacher uses the full 176. The student and similarity head are fitted together on FIT; the teacher retains its approved privileged FIT-response contract. Controls and the response210 path remain fixed.

| Seed | Root HOLD | New TUNE | New Step02 HOLD | New Step03 HOLD | Paired Δ HOLD |
|---|---:|---:|---:|---:|---:|
| 123460 | 0.590445924 | 0.366699605 | 0.589385618 | 0.589385618 | -0.001060306 |
| 123461 | 0.586679262 | 0.366493297 | 0.587946384 | 0.587946384 | +0.001267122 |
| 123462 | 0.585740917 | 0.364184996 | 0.587335756 | 0.587335756 | +0.001594839 |
| **Mean** | **0.587622034** | **0.365792633** | **0.588222586** | **0.588222586** | **+0.000600552** |

The shared PPI input is split into response-predictive 64 and the 112-dimensional PPI remainder that cannot be linearly reconstructed from those 64 on FIT. The residual keeps 65.97% of centered PPI energy. It is an explicit decomposition within one encoder, with no hidden spectral-PPI or mixed PPI/Joung side input. This retains useful detail without supplying the original unadjusted PPI append again. FIT orthogonality is not biological independence.

[Frozen configuration and exact artifact/checkpoint hashes](../../../archive/configs/frozen_direct_mil_single_ppi_candidate_2026-09-28.json). [One consolidated table of every completed arm](ppi_dedup/ALL_ARMS.md). [Machine-readable metrics, diagnostics and provenance](../../../archive/reports/direct_mil_gap/ppi_dedup/all_results.json). The previous pin is preserved.

The most useful matched finding was the student initialization: preserving the same random initial function when changing to residual coordinates improved canonical epoch 16 HOLD by +0.002534307 (0.586649781→0.589184087). This uses an affine coordinate transform, not a pretrained old student. Restricting teacher conditioning to 64 then lost 0.000531300 at the same epoch. On three seeds, learning the similarity head improved mean HOLD by 0.000432857 over fixing it, at the same epoch 16/T0.2/family 4. Final inference calibration to T0.25/family 5 added 0.000388411 to that three-seed mean. These conditional comparisons are not an additive decomposition against the original mixed root.

Completed on 2026-09-28. Numerical experiments ran only through GitHub Actions on the NVIDIA L4.

## Question and fixed reference

Can one physical-PPI input preserve the current shared identity candidate’s performance? The immutable root is `e20_t20_f4`, run 36365010576: canonical HOLD 0.590445924453, three-seed mean HOLD 0.587622034303, mean TUNE 0.364306066481. The canonical result already reached 0.59; the mean did not.

FIT alone fits parameters. The user explicitly authorized HOLD-guided development selection. HOLD therefore is not an independent test estimate. No FIT+TUNE refit. Cluster controls, ctrl19, gene shift, response210 basis/targets/values and decoder are fixed. The teacher retains the original privileged FIT cell/response preprocessing, while each eligible arm freshly fits its biological conditioning from the same identity used by the student and similarity.

## What was duplicated

The root used physical PPI through spectral128 inside Family64, the mixed PPI/Joung source256 inside Family64, and the separate physical-PPI PCA112 student append. Removing only the append is incomplete.

Eligible replacement identities use gene-family annotations, CORUM, and one PPI-union representation. The retained PPI112 is FIT-only PCA of the corrected source-specific union design, not a pure adjacency-only matrix: BioGRID, IntAct, HuRI, APID, Complex Portal and ComPPI interaction blocks, plus provider presence/degree and ComPPI compartment features. `src/rico/priors/interactions.py::build_ppi_union` and `direct_mil_1500_clean_recovery.py::ppi112_features` define this contract. CORUM is a separate dataset; biological overlap with Complex Portal is not a repeated copy of the same input. Deduplication here removes repeated PPI-union entry paths, not the union’s transparent multi-provider evidence. These are hash-pinned materialized source arrays from the verified modern input lineage, not fresh downloads in this tranche. Old Family64 predictions, teacher keys and student predictions are not fitting targets for the new identity. FIT response64 targets provide supervision. CORUM and gene-family biological overlap remains; this is deduplication of repeated physical-PPI inputs, not a claim that biological concepts are disjoint. Control-state features are outside this intervention.

## First screen

Source `2fa679dbb228e92146734026985b05cfd2cb2570`; Actions run [36367284609](https://github.com/pvd232/rico-rebuild/actions/runs/36367284609). Viper `f2d321fc9f5a8fedcf51cdcd090817b267f18fcd1defb9c1c935b765cc7ce264`; all 138 files / 782,527,434 bytes verified. Frozen root replay, reconstructed source fusion, new teacher keys and all 12 predictions passed exact fresh-process replay.

- `drop_append_diagnostic`: delete PPI112, retain both PPI paths inside the original rebuilt Family64. Incomplete deduplication, excluded from production selection.
- `spectral_family64`: gene-family + spectral PPI + CORUM, response-supervised ridge64. One shared64 input to all consumers.
- `physical_family64`: gene-family + physical-PPI PCA112 + CORUM, response-supervised ridge64. One shared64 input to all consumers.
- `split_identity176`: PPI-free gene-family/CORUM ridge64 concatenated with physical PPI112. The entire176 is shared by all consumers.

All four train students at fixed epochs 8/16/20; eligible arms train their own teacher at epoch 25. Temperature0.2, family weight4, all 1427 donors.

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

The best eligible first-screen arm is physical_family64 at epoch 8 (HOLD0.584850991). Dropping the student append loses useful information. A scale mismatch makes the unbalanced common 176 concatenation hard to interpret: PPI dominates its norm and cosine. The follow-up retains only FIT-orthogonal residual PPI information alongside the response-predictive 64 and controls the residual scale. A separate arm learns three source penalties from FIT-only fixed-design ridge leave-one-out prediction.

## FIT-orthogonal residual and learned fusion screen

Source `20049add15846d33353d8bbac8b27914c8bc7a7b`; Actions run [36368005941](https://github.com/pvd232/rico-rebuild/actions/runs/36368005941). Viper `70f26db2f8dac2d9609ba995a5428e39baf99278825561b21fec3c7b377cd6d7`; all 122 files /698,535,065 bytes verified. Every identity, teacher and all 9 student predictions replayed exactly.

The residual is physicalPPI112 minus its FIT least-squares projection on [physical_family64, intercept]. FIT cross covariance is below 7e-15;65.97% of centered PPI energy remains. This is a linear orthogonality statement on FIT, not statistical independence or guaranteed orthogonality out of sample. A single global FIT residual RMS preserves relative coordinate variance. Predictive64 and scaled residual 112 form one saved common 176 identity. Teacher initialization preserves its random64-query core and all cell-tower tensors; new query columns start zero and are learned. No old trained outputs are fitting targets.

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

The residual0.25 arm at epoch 8 improves only slightly over physical_family64 (HOLD0.585009119 vs0.584850991). The next screen decouples similarity-head scaling from the information made available to the student, while all consumers continue to receive the same common 176 identity.

## Consumer-specific similarity heads

All consumers receive one common 176 identity. Similarity is an explicit linear176-to 64 projection initialized [I64,0]. One arm fixes that projection; two learn it from FIT retrieval losses with a Frobenius anchor of 0.1/64. Residual scales4 and1 separate student input detail from raw cosine dominance. The unit-residual learned head improves canonical HOLD to 0.586711249; scale 4 underperforms. Its query-only HOLD is 0.538520, versus0.550547 for the physical-family 64-only arm: adding teacher conditioning detail also changes the privileged donor keys, so these diagnostics motivate a controlled teacher-head test.

Executed source `763e79bd7999aa5253eea7d0260916c4e4946cb3`; Actions run [36368494964](https://github.com/pvd232/rico-rebuild/actions/runs/36368494964); Viper `0596def31212544e8a44c554bc948c4168a4b7e345af15fa729d4b2c1c94cf52`. All 123 files / 696,095,503 bytes verified. All 9 completed predictions and all teachers replayed with maximum absolute error0.0.

| Arm | Epoch | TUNE PD | HOLD PD | Change vs root |
|---|---:|---:|---:|---:|
| residual4_core_similarity | 8 | 0.362015704 | 0.583603305 | -0.006842619 |
| residual4_core_similarity | 16 | 0.361108824 | 0.585015476 | -0.005430448 |
| residual4_core_similarity | 20 | 0.361848240 | 0.585272646 | -0.005173279 |
| residual4_learned_similarity | 8 | 0.359760177 | 0.580395819 | -0.010050105 |
| residual4_learned_similarity | 16 | 0.357343765 | 0.581414330 | -0.009031595 |
| residual4_learned_similarity | 20 | 0.357917579 | 0.581385336 | -0.009060588 |
| residual1_learned_similarity | 8 | 0.364994619 | 0.586711249 | -0.003734675 |
| residual1_learned_similarity | 16 | 0.362167367 | 0.586649781 | -0.003796144 |
| residual1_learned_similarity | 20 | 0.361395483 | 0.586698111 | -0.003747814 |

## Coordinate-consistent initialization and independent sequence

One arm preserves the initial random student function when changing from [cleanFamily64,physicalPPI112] to [cleanFamily64,orthogonalPPIresidual 112]. This is an exact affine reparameterization using FIT transforms, with initial query equality checked numerically on every split. No pretrained old student parameters or predictions are used. Two separate arms add the independently rebuilt ESMC sequence PCA256 plus real availability to the fusion, at penalties0.125/0.5. These use modern refreshed UniProt sequences and the pinned ESMC300M model, never the GO/PPI/ESM composite. Sequence additions are negative and closed. The coordinate correction reaches 0.589184087 HOLD and0.366566530 TUNE at epoch 16; this became the leading clean canonical result for paired confirmation.

Executed source `56f0f23f74b6c9c3314d827d74b5a8780f20f72d`; Actions run [36369314698](https://github.com/pvd232/rico-rebuild/actions/runs/36369314698); Viper `19b3c0beb68dde0bd8ee9338f2d317c46b19065f5890f8f2aff37bd332687f4d`. All 131 files / 710,123,353 bytes verified. All 9 completed predictions and all teachers replayed with maximum absolute error0.0.

| Arm | Epoch | TUNE PD | HOLD PD | Change vs root |
|---|---:|---:|---:|---:|
| residual1_basis_learned | 8 | 0.366131214 | 0.586190809 | -0.004255116 |
| residual1_basis_learned | 16 | 0.366566530 | 0.589184087 | -0.001261837 |
| residual1_basis_learned | 20 | 0.366468406 | 0.587854257 | -0.002591667 |
| residual1_esm0125_learned | 8 | 0.361863425 | 0.577295779 | -0.013150146 |
| residual1_esm0125_learned | 16 | 0.360810387 | 0.577330475 | -0.013115449 |
| residual1_esm0125_learned | 20 | 0.359686015 | 0.576634871 | -0.013811054 |
| residual1_esm050_learned | 8 | 0.366380261 | 0.585280955 | -0.005164970 |
| residual1_esm050_learned | 16 | 0.363760084 | 0.585098373 | -0.005347552 |
| residual1_esm050_learned | 20 | 0.362911207 | 0.584579430 | -0.005866495 |

## Controlled teacher-conditioning head

One common 176 identity feeds every consumer. The only change against each corresponding prior arm is a fixed [I64,0] projection before the teacher’s learned query head. Every newly trained teacher exactly reproduces the parameters and keys of the independently saved first-screen physical_family64 teacher. Source `90a16e4297d20606a563d239b8543f696b2be1fc`; Actions [36369599923](https://github.com/pvd232/rico-rebuild/actions/runs/36369599923); Viper `c0f1ff6323c3a8a4af824140577f9557d5b4627ea3041e6c35af5be0f6fd9aab`. All 129 files / 698,614,331 bytes verified; all 9 predictions replay exactly.

The conditioning restriction does not help: matched epoch 16 with corrected initialization falls from 0.589184087 to 0.588652787 (−0.000531300 HOLD). The lower query-only score observed earlier was not sufficient evidence that full teacher conditioning was the source of the final-score loss. Both conditioning heads were carried into paired confirmation below.

| Arm | Epoch | TUNE PD | HOLD PD | Change vs root |
|---|---:|---:|---:|---:|
| residual1_learned_similarity | 8 | 0.364262369 | 0.586354248 | -0.004091677 |
| residual1_learned_similarity | 16 | 0.361591840 | 0.586208978 | -0.004236946 |
| residual1_learned_similarity | 20 | 0.360905221 | 0.586933437 | -0.003512487 |
| residual4_core_similarity | 8 | 0.360254544 | 0.580437228 | -0.010008696 |
| residual4_core_similarity | 16 | 0.359749287 | 0.582969230 | -0.007476694 |
| residual4_core_similarity | 20 | 0.360127509 | 0.583304853 | -0.007141071 |
| residual1_basis_learned | 8 | 0.364782241 | 0.585507549 | -0.004938376 |
| residual1_basis_learned | 16 | 0.365475604 | 0.588652787 | -0.001793138 |
| residual1_basis_learned | 20 | 0.365311998 | 0.587469114 | -0.002976810 |

## Paired confirmation and bounded scorer refinement

The same configuration is evaluated at all three student seeds123460/123461/123462. The two canonical epoch 16 retrainings exactly reproduce their prior checkpoints and predictions. Checkpoints14/16/18 and a2x2 epoch 16 scorer grid are predefined. Equal-weight coefficient averaging is a separate model and is never reported as the mean of individual scores.

Source `aa555d69069bea0624562545f5184a40854b413b`; Actions [36370247779](https://github.com/pvd232/rico-rebuild/actions/runs/36370247779); Viper `d08c89c53b9c938461e010b74e8a18d3f871c2101815d31074730d38bb0d515a`. All 322 files / 1,846,700,742 bytes verified. Fresh-process replay maximum error0.0.

| Configuration | Mean TUNE | Mean individual HOLD | Averaged-prediction HOLD | Mean change vs root |
|---|---:|---:|---:|---:|
| core_basis_learned_e14_t20_f4 | 0.365221678 | 0.587400754 | 0.588886748 | -0.000221280 |
| core_basis_learned_e16_t20_f4 | 0.364657617 | 0.587838821 | 0.589428759 | +0.000216787 |
| core_basis_learned_e16_t20_f5 | 0.365306245 | 0.587070457 | 0.588529639 | -0.000551577 |
| core_basis_learned_e16_t25_f4 | 0.363894585 | 0.587697163 | 0.588838225 | +0.000075129 |
| core_basis_learned_e16_t25_f5 | 0.365329041 | 0.588182287 | 0.589223110 | +0.000560253 |
| core_basis_learned_e18_t20_f4 | 0.365111513 | 0.587172003 | 0.588752849 | -0.000450031 |
| full_basis_learned_e14_t20_f4 | 0.366000420 | 0.587551415 | 0.588832183 | -0.000070619 |
| full_basis_learned_e16_t20_f4 | 0.365454979 | 0.587834175 | 0.589186771 | +0.000212141 |
| full_basis_learned_e16_t20_f5 | 0.365894252 | 0.587106227 | 0.588312457 | -0.000515808 |
| full_basis_learned_e16_t25_f4 | 0.364448449 | 0.587607042 | 0.588593556 | -0.000014992 |
| full_basis_learned_e16_t25_f5 | 0.365792633 | 0.588222586 | 0.589101733 | +0.000600552 |
| full_basis_learned_e18_t20_f4 | 0.366000841 | 0.587417669 | 0.588742695 | -0.000204365 |

Every completed individual and ensemble arm follows. Step02 and Step03 HOLD are identical throughout this investigation: the fixed decoder/control shift is the only readout. The scorer-counterfactual rows retain the original training objective at T0.2/family 4; their inference scorer is explicit in the configuration.

| Arm | Seed | TUNE PD | Step02/Step03 HOLD PD |
|---|---:|---:|---:|
| full_basis_learned_e14_t20_f4 | 123460 | 0.367014407 | 0.587531286 |
| full_basis_learned_e16_t20_f4 | 123460 | 0.366566530 | 0.589184087 |
| full_basis_learned_e16_t25_f4 | 123460 | 0.365476393 | 0.588627963 |
| full_basis_learned_e16_t20_f5 | 123460 | 0.366857857 | 0.588661834 |
| full_basis_learned_e16_t25_f5 | 123460 | 0.366699605 | 0.589385618 |
| full_basis_learned_e18_t20_f4 | 123460 | 0.367010932 | 0.587402113 |
| full_basis_learned_e14_t20_f4 | 123461 | 0.366195113 | 0.587383492 |
| full_basis_learned_e16_t20_f4 | 123461 | 0.366207924 | 0.587641197 |
| full_basis_learned_e16_t25_f4 | 123461 | 0.365087445 | 0.587555494 |
| full_basis_learned_e16_t20_f5 | 123461 | 0.366710673 | 0.586588885 |
| full_basis_learned_e16_t25_f5 | 123461 | 0.366493297 | 0.587946384 |
| full_basis_learned_e18_t20_f4 | 123461 | 0.366220284 | 0.587172437 |
| full_basis_learned_e14_t20_f4 | 123462 | 0.364791738 | 0.587739469 |
| full_basis_learned_e16_t20_f4 | 123462 | 0.363590483 | 0.586677242 |
| full_basis_learned_e16_t25_f4 | 123462 | 0.362781509 | 0.586637669 |
| full_basis_learned_e16_t20_f5 | 123462 | 0.364114225 | 0.586067962 |
| full_basis_learned_e16_t25_f5 | 123462 | 0.364184996 | 0.587335756 |
| full_basis_learned_e18_t20_f4 | 123462 | 0.364771309 | 0.587678458 |
| core_basis_learned_e14_t20_f4 | 123460 | 0.366025484 | 0.587156496 |
| core_basis_learned_e16_t20_f4 | 123460 | 0.365475604 | 0.588652787 |
| core_basis_learned_e16_t25_f4 | 123460 | 0.364690192 | 0.588356463 |
| core_basis_learned_e16_t20_f5 | 123460 | 0.366056028 | 0.587904319 |
| core_basis_learned_e16_t25_f5 | 123460 | 0.366064441 | 0.588856499 |
| core_basis_learned_e18_t20_f4 | 123460 | 0.365878309 | 0.586911481 |
| core_basis_learned_e14_t20_f4 | 123461 | 0.365576772 | 0.587367339 |
| core_basis_learned_e16_t20_f4 | 123461 | 0.365671584 | 0.588263422 |
| core_basis_learned_e16_t25_f4 | 123461 | 0.364717466 | 0.588150556 |
| core_basis_learned_e16_t20_f5 | 123461 | 0.366351642 | 0.587286096 |
| core_basis_learned_e16_t25_f5 | 123461 | 0.366192281 | 0.588498361 |
| core_basis_learned_e18_t20_f4 | 123461 | 0.365520582 | 0.587344896 |
| core_basis_learned_e14_t20_f4 | 123462 | 0.364062779 | 0.587678427 |
| core_basis_learned_e16_t20_f4 | 123462 | 0.362825662 | 0.586600254 |
| core_basis_learned_e16_t25_f4 | 123462 | 0.362276096 | 0.586584471 |
| core_basis_learned_e16_t20_f5 | 123462 | 0.363511066 | 0.586020955 |
| core_basis_learned_e16_t25_f5 | 123462 | 0.363730402 | 0.587192002 |
| core_basis_learned_e18_t20_f4 | 123462 | 0.363935649 | 0.587259632 |
| core_basis_learned_e14_t20_f4 | equal3 average | 0.366149446 | 0.588886748 |
| core_basis_learned_e16_t20_f4 | equal3 average | 0.365857321 | 0.589428759 |
| core_basis_learned_e16_t20_f5 | equal3 average | 0.366388642 | 0.588529639 |
| core_basis_learned_e16_t25_f4 | equal3 average | 0.364741657 | 0.588838225 |
| core_basis_learned_e16_t25_f5 | equal3 average | 0.366084367 | 0.589223110 |
| core_basis_learned_e18_t20_f4 | equal3 average | 0.366249851 | 0.588752849 |
| full_basis_learned_e14_t20_f4 | equal3 average | 0.366902303 | 0.588832183 |
| full_basis_learned_e16_t20_f4 | equal3 average | 0.366521890 | 0.589186771 |
| full_basis_learned_e16_t20_f5 | equal3 average | 0.366851691 | 0.588312457 |
| full_basis_learned_e16_t25_f4 | equal3 average | 0.365206673 | 0.588593556 |
| full_basis_learned_e16_t25_f5 | equal3 average | 0.366463525 | 0.589101733 |
| full_basis_learned_e18_t20_f4 | equal3 average | 0.367028709 | 0.588742695 |

## Matched similarity regularization and root averaging control

The shared identity, full 176 teacher, corrected initialization and student optimizer stay fixed. Freeze the similarity projection at [I64,0] or increase its anchor from 0.1 to 1.0. Both lose against the original learned-head recipe. Original frozen root predictions are separately averaged over the same three seeds, with identical decoder, shift and truth hashes. Root averaging gives0.589628222 HOLD; the preceding best clean average0.589428759 is lower by 0.000199462. Averaging therefore is not evidence that deduplication itself improved the ensemble.

Source `9d8fb82e2939d25f5dc8df538744f23a1a79b593`; Actions [36371069099](https://github.com/pvd232/rico-rebuild/actions/runs/36371069099); Viper `b0b8fd6ba6b2bc398437a225dd073e3d19f83be8ede177e039a60270a2a71785`. All 234 files / 1,288,071,566 bytes verified. Fresh-process replay maximum error0.0.

| Configuration | Mean TUNE | Mean individual HOLD | Averaged-prediction HOLD | Mean change vs root |
|---|---:|---:|---:|---:|
| fixed_basis_learned_e14_t20_f4 | 0.366007269 | 0.587139907 | 0.588294567 | -0.000482127 |
| fixed_basis_learned_e16_t20_f4 | 0.365581589 | 0.587401318 | 0.588608126 | -0.000220716 |
| fixed_basis_learned_e18_t20_f4 | 0.366003609 | 0.587157643 | 0.588314348 | -0.000464391 |
| strong_basis_learned_e14_t20_f4 | 0.366113429 | 0.587333753 | 0.588502589 | -0.000288281 |
| strong_basis_learned_e16_t20_f4 | 0.365686610 | 0.587589000 | 0.588810380 | -0.000033035 |
| strong_basis_learned_e18_t20_f4 | 0.366081814 | 0.587341379 | 0.588510028 | -0.000280656 |

Every completed individual and ensemble arm follows. Step02 and Step03 HOLD are identical throughout this investigation: the fixed decoder/control shift is the only readout. The scorer-counterfactual rows retain the original training objective at T0.2/family 4; their inference scorer is explicit in the configuration.

| Arm | Seed | TUNE PD | Step02/Step03 HOLD PD |
|---|---:|---:|---:|
| fixed_basis_learned_e14_t20_f4 | 123460 | 0.366939874 | 0.586968035 |
| fixed_basis_learned_e16_t20_f4 | 123460 | 0.366558660 | 0.588689424 |
| fixed_basis_learned_e18_t20_f4 | 123460 | 0.366984940 | 0.587213739 |
| fixed_basis_learned_e14_t20_f4 | 123461 | 0.366198867 | 0.587062356 |
| fixed_basis_learned_e16_t20_f4 | 123461 | 0.366249583 | 0.587281118 |
| fixed_basis_learned_e18_t20_f4 | 123461 | 0.366197220 | 0.586837412 |
| fixed_basis_learned_e14_t20_f4 | 123462 | 0.364883065 | 0.587389332 |
| fixed_basis_learned_e16_t20_f4 | 123462 | 0.363936524 | 0.586233412 |
| fixed_basis_learned_e18_t20_f4 | 123462 | 0.364828667 | 0.587421778 |
| strong_basis_learned_e14_t20_f4 | 123460 | 0.367035010 | 0.587185970 |
| strong_basis_learned_e16_t20_f4 | 123460 | 0.366726559 | 0.588869380 |
| strong_basis_learned_e18_t20_f4 | 123460 | 0.367082543 | 0.587410495 |
| strong_basis_learned_e14_t20_f4 | 123461 | 0.366317178 | 0.587209779 |
| strong_basis_learned_e16_t20_f4 | 123461 | 0.366313117 | 0.587487727 |
| strong_basis_learned_e18_t20_f4 | 123461 | 0.366281473 | 0.587034644 |
| strong_basis_learned_e14_t20_f4 | 123462 | 0.364988099 | 0.587605511 |
| strong_basis_learned_e16_t20_f4 | 123462 | 0.364020152 | 0.586409891 |
| strong_basis_learned_e18_t20_f4 | 123462 | 0.364881425 | 0.587578997 |
| fixed_basis_learned_e14_t20_f4 | equal3 average | 0.366882722 | 0.588294567 |
| fixed_basis_learned_e16_t20_f4 | equal3 average | 0.366609266 | 0.588608126 |
| fixed_basis_learned_e18_t20_f4 | equal3 average | 0.367010516 | 0.588314348 |
| strong_basis_learned_e14_t20_f4 | equal3 average | 0.366997719 | 0.588502589 |
| strong_basis_learned_e16_t20_f4 | equal3 average | 0.366712290 | 0.588810380 |
| strong_basis_learned_e18_t20_f4 | equal3 average | 0.367093725 | 0.588510028 |
| Frozen root equal3 average | equal3 average | 0.365583622 | 0.589628222 |

## Final scorer neighbors and standalone serving replay

The neighboring settings T0.3/family 5,T0.25/family 6 andT0.3/family 6 did not improve the selected paired mean. No student, teacher, identity or similarity weights were retrained in this final run. Original training remainsT0.2/family 4; the selected inference T0.25/family 5 is a documented scorer calibration, not aligned training=inference.

| Configuration | Mean TUNE | Mean individual HOLD | Equal3 prediction HOLD | Mean Δ vs root |
|---|---:|---:|---:|---:|
| core_basis_learned_e16_t20_f4 | 0.364657617 | 0.587838821 | 0.589428759 | +0.000216787 |
| core_basis_learned_e16_t25_f5 | 0.365329041 | 0.588182287 | 0.589223110 | +0.000560253 |
| core_basis_learned_e16_t25_f6 | 0.365157323 | 0.586301492 | 0.587262960 | -0.001320542 |
| core_basis_learned_e16_t30_f5 | 0.364758832 | 0.588148085 | 0.588927355 | +0.000526051 |
| core_basis_learned_e16_t30_f6 | 0.364977628 | 0.586852887 | 0.587572365 | -0.000769148 |
| full_basis_learned_e16_t20_f4 | 0.365454979 | 0.587834175 | 0.589186771 | +0.000212141 |
| full_basis_learned_e16_t25_f5 | 0.365792633 | 0.588222586 | 0.589101733 | +0.000600552 |
| full_basis_learned_e16_t25_f6 | 0.365380221 | 0.586223103 | 0.587032070 | -0.001398931 |
| full_basis_learned_e16_t30_f5 | 0.365099843 | 0.588146391 | 0.588814754 | +0.000524357 |
| full_basis_learned_e16_t30_f6 | 0.365147255 | 0.586767989 | 0.587383724 | -0.000854045 |

All 40 final individual/ensemble rows are in the consolidated table. The best clean equal3 ensemble is 0.589428759, still below the matched root ensemble0.589628222 by 0.000199462. It is a separate three-model diagnostic and is not the frozen single-student candidate. Three-seed confirmation varies only student initialization; the teacher and identity are fixed.

The standalone implementation is [single_ppi_direct_mil.py](../../src/rico/domain/single_ppi_direct_mil.py). It takes the complete saved student/similarity checkpoint, shared identities, FIT teacher keys, donor coefficients, decoder and predicted gene shift explicitly. It reads no old Family64/teacher files, response truth, experiment roots or opaque source caches. The serving bundle covers the pinned2057 perturbations. Rebuilding source transforms for additional genes is a separate feature-production task.

All 6 archived models and all 30 individual plus 10 averaged scorer predictions replay exactly in a fresh process, maximum absolute error0.0. All 255 cloud files totaling1,525,231,115 bytes were verified. The source commit for serving is `eba63c0541b196985f162b778c4d87eec16fdce8`; the training commit is separately pinned as `aa555d69069bea0624562545f5184a40854b413b`. Donor values are unchanged; the serving file merely repackages the fixed response-target array.

Example after restoring the hash-verified `bundle/` from the pinned Viper revision, on the L4:

```python
from pathlib import Path
import numpy as np
import torch
from rico.domain.single_ppi_direct_mil import load_student, predict_coefficients, decode_coefficients

b = Path("bundle")
z = np.load(b / "identity.npz", allow_pickle=False)
keys = np.load(b / "teachers/full_basis_learned/keys.npz", allow_pickle=False)["keys"]
values = np.load(b / "donor_values.npz", allow_pickle=False)["coefficients"]
as_cuda = lambda x: torch.as_tensor(x, device="cuda")
model = load_student(b / "checkpoints/full_basis_learned/s123460.pt")
pred = predict_coefficients(
    model, as_cuda(z["identity_hold"]), as_cuda(z["identity_fit"]),
    as_cuda(keys), as_cuda(values), temperature=0.25, family_weight=5.0,
)
decoder = np.load(b / "decoder.npz", allow_pickle=False)["decoder"]
shift = np.load(b / "control_shifts.npz", allow_pickle=False)["hold"]
gene_delta = decode_coefficients(pred["coefficients"], decoder, shift)
# Row order is z["perts_hold"]; no HOLD response truth is needed.
```

## Selected diagnostics

The FIT identity rank/cosine below describe the learned 64 similarity output; the student query is a distinct128-dimensional head. TUNE teacher alignment/identity loss is not computed because privileged teacher response bags are FIT-only. Nulls in receipts do not mean a zero loss. Training losses use the training scorer; final inference coefficient diagnostics use the selected scorer.

| Diagnostic | 123460 | 123461 | 123462 |
|---|---:|---:|---:|
| FIT coefficient row correlation | 0.699997083 | 0.699160038 | 0.700831764 |
| TUNE coefficient row correlation | 0.618937608 | 0.619085700 | 0.614134670 |
| FIT student–teacher cosine | 0.835920215 | 0.834166884 | 0.833860457 |
| FIT similarity stable rank | 22.702993393 | 22.776987076 | 22.731197357 |
| FIT similarity mean pair cosine | 0.009860270 | 0.009655247 | 0.009664017 |
| FIT student-query stable rank | 7.827460289 | 7.087986946 | 8.244250298 |
| FIT student-query mean pair cosine | 0.140939996 | 0.143424928 | 0.140723601 |
| HOLD query-only PD atT0.25 | 0.520161167 | 0.520487740 | 0.518660895 |
| HOLD mean effective donors, entropy | 215.481277466 | 217.281051636 | 218.774810791 |
| HOLD mean effective donors, Simpson | 80.698417664 | 80.245353699 | 82.317665100 |
| HOLD mean entropy | 4.728805542 | 4.742506504 | 4.733853340 |
| HOLD top1 donor mass | 0.108512364 | 0.108001858 | 0.110157639 |
| HOLD top10 donor mass | 0.443762839 | 0.442250729 | 0.443201244 |
| HOLD family logit standard deviation | 0.821385443 | 0.820129216 | 0.817604959 |
| HOLD response logit standard deviation | 0.814454615 | 0.810670316 | 0.807034314 |

All 1427 FIT donors remain eligible for TUNE/HOLD; FIT excludes the query’s own donor. Effective support describes softmax concentration, not a graph-node or catalog-coverage reduction. Full FIT/TUNE/HOLD entropy and concentration, each logit component, loss terms and prediction/checkpoint hashes are in the per-arm JSON.

## Execution and archive accounting

160 candidate result rows plus one newly evaluated root ensemble control are accounted for; repeated recipes and replay rows are retained, not counted as independent training evidence. Every run completed on the L4 with exact fresh-process replay.

| Actions run / receipts | Executed source | Viper revision | Candidate rows | Verified files |
|---|---|---|---:|---:|
| [36367284609](https://github.com/pvd232/rico-rebuild/actions/runs/36367284609) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36367284609-1) | `2fa679dbb228e92146734026985b05cfd2cb2570` | `f2d321fc9f5a8fedcf51cdcd090817b267f18fcd1defb9c1c935b765cc7ce264` | 12 | 138 |
| [36368005941](https://github.com/pvd232/rico-rebuild/actions/runs/36368005941) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36368005941-1) | `20049add15846d33353d8bbac8b27914c8bc7a7b` | `70f26db2f8dac2d9609ba995a5428e39baf99278825561b21fec3c7b377cd6d7` | 9 | 122 |
| [36368494964](https://github.com/pvd232/rico-rebuild/actions/runs/36368494964) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36368494964-1) | `763e79bd7999aa5253eea7d0260916c4e4946cb3` | `0596def31212544e8a44c554bc948c4168a4b7e345af15fa729d4b2c1c94cf52` | 9 | 123 |
| [36369314698](https://github.com/pvd232/rico-rebuild/actions/runs/36369314698) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36369314698-1) | `56f0f23f74b6c9c3314d827d74b5a8780f20f72d` | `19b3c0beb68dde0bd8ee9338f2d317c46b19065f5890f8f2aff37bd332687f4d` | 9 | 131 |
| [36369599923](https://github.com/pvd232/rico-rebuild/actions/runs/36369599923) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36369599923-1) | `90a16e4297d20606a563d239b8543f696b2be1fc` | `c0f1ff6323c3a8a4af824140577f9557d5b4627ea3041e6c35af5be0f6fd9aab` | 9 | 129 |
| [36370247779](https://github.com/pvd232/rico-rebuild/actions/runs/36370247779) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36370247779-1) | `aa555d69069bea0624562545f5184a40854b413b` | `d08c89c53b9c938461e010b74e8a18d3f871c2101815d31074730d38bb0d515a` | 48 | 322 |
| [36371069099](https://github.com/pvd232/rico-rebuild/actions/runs/36371069099) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36371069099-1) | `9d8fb82e2939d25f5dc8df538744f23a1a79b593` | `b0b8fd6ba6b2bc398437a225dd073e3d19f83be8ede177e039a60270a2a71785` | 24 | 234 |
| [36371881842](https://github.com/pvd232/rico-rebuild/actions/runs/36371881842) / [receipts](../../../archive/reports/direct_mil_gap/ppi_dedup/36371881842-1) | `eba63c0541b196985f162b778c4d87eec16fdce8` | `44e203f58842dfbd34796024aa05e6fa740d0b990ccec8c3f32a8d6ad5e38838` | 40 | 255 |

All fits use FIT observations only; there is no FIT+TUNE refit. Individual predictions are frozen before their own evaluation, while earlier HOLD evaluations guide subsequent development probes by explicit authorization. Thus HOLD-response access before the final recipe freeze is **yes**, and HOLD is a development metric. The restored-treated/current-control population is unchanged throughout this tranche. The0.574751 baseline used another truth contract, so claiming a recovered fraction of that historical gap here would be misleading.
