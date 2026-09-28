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

## Consumer-specific similarity heads

All consumers receive one common176 identity. Similarity is an explicit linear176-to64 projection initialized [I64,0]. One arm fixes that projection; two learn it from FIT retrieval losses with a Frobenius anchor of0.1/64. Residual scales4 and1 separate student input detail from raw cosine dominance. The unit-residual learned head improves canonical HOLD to0.586711249; scale4 underperforms. Its query-only HOLD is0.538520, versus0.550547 for the physical-family64-only arm: adding teacher conditioning detail also changes the privileged donor keys, so these diagnostics motivate a controlled teacher-head test.

Executed source `763e79bd7999aa5253eea7d0260916c4e4946cb3`; Actions run [36368494964](https://github.com/pvd232/rico-rebuild/actions/runs/36368494964); Viper `0596def31212544e8a44c554bc948c4168a4b7e345af15fa729d4b2c1c94cf52`. All 123 files / 696,095,503 bytes verified. All9 completed predictions and all teachers replayed with maximum absolute error0.0.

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

One arm preserves the initial random student function when changing from [cleanFamily64,physicalPPI112] to [cleanFamily64,orthogonalPPIresidual112]. This is an exact affine reparameterization using FIT transforms, with initial query equality checked numerically on every split. No pretrained old student parameters or predictions are used. Two separate arms add the independently rebuilt ESMC sequence PCA256 plus real availability to the fusion, at penalties0.125/0.5. These use modern refreshed UniProt sequences and the pinned ESMC300M model, never the GO/PPI/ESM composite. Sequence additions are negative and closed. The coordinate correction reaches0.589184087 HOLD and0.366566530 TUNE at epoch16; this is now the best clean canonical result, pending paired confirmation.

Executed source `56f0f23f74b6c9c3314d827d74b5a8780f20f72d`; Actions run [36369314698](https://github.com/pvd232/rico-rebuild/actions/runs/36369314698); Viper `19b3c0beb68dde0bd8ee9338f2d317c46b19065f5890f8f2aff37bd332687f4d`. All 131 files / 710,123,353 bytes verified. All9 completed predictions and all teachers replayed with maximum absolute error0.0.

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
