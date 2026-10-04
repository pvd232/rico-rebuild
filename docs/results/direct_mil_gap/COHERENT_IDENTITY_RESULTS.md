# Complete-source coherent identity closeout

A consistent candidate is now built and replay-verified: **graph_separate**, common identity width **176**, teacher trained for 10 epochs, student trained for 8 epochs, scorer T=0.2/biological weight=4. Canonical HOLD **0.574781731**, three-seed mean **0.575719779**. The model's biological inputs have one source entry each, and student, rebuilt teacher conditioning and similarity use the same versioned identity.

The prior hybrid reference remains **0.590255683** canonical HOLD. The new candidate changes HOLD by **-0.015473952**. This work establishes an executable coherent model; it does not establish that source consistency is performance-neutral or that 0.59 has been restored. The existing frozen production config was not overwritten.

## What changed

The earlier clean identity probes restricted graph support to 2,057 target genes and capped incoming PPI/GO neighbors at 20. This reconstruction retains all globally resolved physical neighbors, all GO memberships, complete co-complex neighborhoods and curated directed regulatory evidence. Physical edges reported by multiple providers are merged to one binary neighbor feature. CORUM and ComplexPortal co-complex evidence is merged within its own typed source block.

The retained physical source has **17,237 neighbor columns**, **15,223 outside the target panel**, and **553,967 target-to-neighbor incidences**. It covers 2,049/2,057 target genes; missing-source rows remain in the model. Sequence coverage is 2,039/2,057. There is no imputation from response truth for missing biological sources.

The first experiment compresses all nine source blocks to one response-supervised 64-D identity. The second keeps disjoint response64 and unsupervised graph112 branches, with either physical PPI alone or all graph-derived sources assigned to graph112. Every consumer receives the entire same 64/176-dimensional identity. These are ridge/PCA models over graph profiles, **not a new TxPert GNN result**.

No old Family64/144 vectors or trained teacher keys enter any new model. The only values read from the old shared Family archive are the already-frozen response target basis, mean and scale; these define response coordinates and are not biological embeddings. All models use the restored response population and the frozen cluster-predicted control/shift path.

## Exact source ownership

| Entry | Source | Construction used here |
|---|---|---|
| complex_neighbors | CORUM + ComplexPortal co-complex neighbor union | Reparse raw CORUM complexes and merge with verified ComplexPortal neighbor evidence |
| domain | Pfam | Reuse verified Pfam membership features |
| family | HGNC groups | Reuse verified globally mapped raw HGNC membership features |
| go_annotations | UniProt GO memberships | Reparse pinned raw UniProt GO annotation TSVs; all membership columns |
| localization | ComPPI localizations | Reuse verified ComPPI compartment features |
| physical_neighbors | BioGRID, IntAct, HuRI, APID, ComPPI physical edges merged to one binary neighbor matrix | Rebuild full-neighbor union from verified globally mapped provider edge arrays; no PCA/diffusion copy elsewhere |
| reactome | Reactome | Reuse verified full human Reactome membership features |
| regulatory_neighbors | DoRothEA + CollecTRI merged directed, signed evidence | Reparse pinned DoRothEA/CollecTRI signed and unsigned edges; global identifiers, incoming/outgoing typed columns |
| sequence | UniProt sequences / ESMC300M | Reuse hash-pinned ESMC outputs only for verified globally mapped UniProt sequences; missing rows retained |

Primitive source derivatives are reused with verified hashes and Viper ancestry; they are not freshly downloaded in this run. No unverified learned cache is used. Related biology across distinct databases can overlap. The invariant removes repeated feature paths from the same prior, not legitimate biological overlap.

## Selected aligned configuration

| Seed | TUNE PD | HOLD PD | Query-only HOLD |
|---|---:|---:|---:|
| 123460 | 0.356985015 | 0.574781731 | 0.543666957 |
| 123461 | 0.356638698 | 0.576258876 | 0.546090964 |
| 123462 | 0.357594197 | 0.576118731 | 0.545125688 |
| Mean | 0.357072637 | 0.575719779 | 0.544961203 |

The graph/non-graph structure was chosen to match the requested architecture, not because it was the global maximum-TUNE arm. Its epoch 8 and scorer **frozen_graph_separate_t0.2_f4** were the within-architecture TUNE winners. Canonical HOLD had already been observed when deciding what to package; the two additional seed predictions froze before their HOLD evaluation. The global maximum-TUNE all-source 64-D configuration scored lower on HOLD and is fully reported below. Teacher randomness is not independently repeated: these seeds measure student variability conditional on one FIT-trained teacher.

Canonical diagnostics: FIT/TUNE coefficient row correlation **0.662043 / 0.609554**; student-to-teacher cosine **0.769218**; biological identity stable rank **33.416**; student stable rank **7.198**. All **1,427** FIT donors remain available. HOLD entropy-equivalent donor support is **328.5**, with mean top-one mass **0.099**. These are measured diagnostics, not proof that the remaining performance gap has a single cause.

## Every completed evaluation (including reused references)

All HOLD entries below use historical treated cells/current controls. Step02 and Step03 are identical: no new Step03 calibration is fitted. Original-truth HOLD is also stored per arm in the machine-readable accounting; it should not be confused with the primary restored-population comparison.

| Run | Arm | Retrained student? | TUNE PD | Step02 HOLD | Step03 HOLD | Δ HOLD vs 0.590255683 |
|---|---|---|---:|---:|---:|---:|
| 36360348028 | full_support_a2_e8_s123460 | yes | 0.357929529 | 0.569648950 | 0.569648950 | -0.020606733 |
| 36360348028 | full_support_a2_e16_s123460 | yes | 0.357042086 | 0.567947127 | 0.567947127 | -0.022308556 |
| 36360348028 | full_support_a20_e8_s123460 | yes | 0.357919336 | 0.572680427 | 0.572680427 | -0.017575256 |
| 36360348028 | full_support_a20_e16_s123460 | yes | 0.357151042 | 0.571393723 | 0.571393723 | -0.018861960 |
| 36360348028 | full_support_a200_e8_s123460 | yes | 0.346593820 | 0.559152768 | 0.559152768 | -0.031102915 |
| 36360348028 | full_support_a200_e16_s123460 | yes | 0.348272808 | 0.561759933 | 0.561759933 | -0.028495750 |
| 36360601436 | physical_separate_e8_s123460 | yes | 0.357095348 | 0.574607308 | 0.574607308 | -0.015648375 |
| 36360601436 | physical_separate_e16_s123460 | yes | 0.357211005 | 0.573980939 | 0.573980939 | -0.016274744 |
| 36360601436 | graph_separate_e8_s123460 | yes | 0.356985015 | 0.574781731 | 0.574781731 | -0.015473952 |
| 36360601436 | graph_separate_e16_s123460 | yes | 0.356314885 | 0.572634269 | 0.572634269 | -0.017621414 |
| 36360797584 | frozen_full_support_a2_t0.1_f4 | no | 0.350315645 | 0.556049229 | 0.556049229 | -0.034206454 |
| 36360797584 | frozen_full_support_a2_t0.1_f8 | no | 0.342979314 | 0.545315411 | 0.545315411 | -0.044940272 |
| 36360797584 | frozen_full_support_a2_t0.1_f12 | no | 0.336633799 | 0.535350201 | 0.535350201 | -0.054905482 |
| 36360797584 | frozen_full_support_a2_t0.2_f4 | no | 0.357929529 | 0.569648950 | 0.569648950 | -0.020606733 |
| 36360797584 | frozen_full_support_a2_t0.2_f8 | no | 0.349133469 | 0.553533079 | 0.553533079 | -0.036722604 |
| 36360797584 | frozen_full_support_a2_t0.2_f12 | no | 0.339355595 | 0.539025537 | 0.539025537 | -0.051230145 |
| 36360797584 | frozen_full_support_a2_t0.4_f4 | no | 0.353962062 | 0.569436042 | 0.569436042 | -0.020819641 |
| 36360797584 | frozen_full_support_a2_t0.4_f8 | no | 0.352793057 | 0.558777697 | 0.558777697 | -0.031477986 |
| 36360797584 | frozen_full_support_a2_t0.4_f12 | no | 0.340805217 | 0.541959767 | 0.541959767 | -0.048295916 |
| 36360797584 | frozen_graph_separate_t0.1_f4 | no | 0.354300250 | 0.566797819 | 0.566797819 | -0.023457863 |
| 36360797584 | frozen_graph_separate_t0.1_f8 | no | 0.344003015 | 0.555024373 | 0.555024373 | -0.035231310 |
| 36360797584 | frozen_graph_separate_t0.1_f12 | no | 0.332140701 | 0.543718565 | 0.543718565 | -0.046537118 |
| 36360797584 | frozen_graph_separate_t0.2_f4 | no | 0.356985015 | 0.574781731 | 0.574781731 | -0.015473952 |
| 36360797584 | frozen_graph_separate_t0.2_f8 | no | 0.352385995 | 0.566983972 | 0.566983972 | -0.023271711 |
| 36360797584 | frozen_graph_separate_t0.2_f12 | no | 0.338781076 | 0.550517111 | 0.550517111 | -0.039738572 |
| 36360797584 | frozen_graph_separate_t0.4_f4 | no | 0.341047980 | 0.554262598 | 0.554262598 | -0.035993085 |
| 36360797584 | frozen_graph_separate_t0.4_f8 | no | 0.351791326 | 0.567768620 | 0.567768620 | -0.022487063 |
| 36360797584 | frozen_graph_separate_t0.4_f12 | no | 0.340441140 | 0.552369138 | 0.552369138 | -0.037886545 |
| 36360797584 | frozen_physical_separate_t0.1_f4 | no | 0.353981081 | 0.566748790 | 0.566748790 | -0.023506893 |
| 36360797584 | frozen_physical_separate_t0.1_f8 | no | 0.346185690 | 0.553804772 | 0.553804772 | -0.036450911 |
| 36360797584 | frozen_physical_separate_t0.1_f12 | no | 0.338163696 | 0.538700659 | 0.538700659 | -0.051555024 |
| 36360797584 | frozen_physical_separate_t0.2_f4 | no | 0.357211005 | 0.573980939 | 0.573980939 | -0.016274744 |
| 36360797584 | frozen_physical_separate_t0.2_f8 | no | 0.355221406 | 0.565476958 | 0.565476958 | -0.024778725 |
| 36360797584 | frozen_physical_separate_t0.2_f12 | no | 0.346403050 | 0.547104171 | 0.547104171 | -0.043151512 |
| 36360797584 | frozen_physical_separate_t0.4_f4 | no | 0.340294831 | 0.552690830 | 0.552690830 | -0.037564853 |
| 36360797584 | frozen_physical_separate_t0.4_f8 | no | 0.354454802 | 0.565503218 | 0.565503218 | -0.024752465 |
| 36360797584 | frozen_physical_separate_t0.4_f12 | no | 0.349225014 | 0.550893711 | 0.550893711 | -0.039361972 |
| 36360797584 | aligned_full_support_a2_e8_s123460 | yes | 0.357929529 | 0.569648950 | 0.569648950 | -0.020606733 |
| 36360797584 | aligned_full_support_a2_e16_s123460 | yes | 0.357042086 | 0.567947127 | 0.567947127 | -0.022308556 |
| 36360797584 | aligned_full_support_a2_e8_s123461 | yes | 0.357911691 | 0.569259677 | 0.569259677 | -0.020996006 |
| 36360797584 | aligned_full_support_a2_e8_s123462 | yes | 0.357535669 | 0.569426419 | 0.569426419 | -0.020829264 |
| 36361226459 | graph_separate_e8_s123460 | no | 0.356985015 | 0.574781731 | 0.574781731 | -0.015473952 |
| 36361226459 | graph_separate_e8_s123461 | yes | 0.356638698 | 0.576258876 | 0.576258876 | -0.013996807 |
| 36361226459 | graph_separate_e8_s123462 | yes | 0.357594197 | 0.576118731 | 0.576118731 | -0.014136952 |

## Verification and limitations

Each run passed fresh-process replay with maximum absolute prediction error 0.0. The first two runs additionally replayed source-block transforms and rebuilt teacher keys; the final scorer run replayed every frozen/realigned prediction. Exact same-identity array checks connect teacher queries, student features and biological similarity. FIT-only fitting and within-architecture TUNE selection are recorded per arm; no FIT+TUNE refit occurs.

`all_arm_accounting.json` records FIT/TUNE coefficient row correlations, separate loss terms, teacher alignment, both identity stable ranks and pair cosines, query-only HOLD, donor entropy/concentration, and biological/response logit contributions. It also records input hashes, teacher/student checkpoint hashes, HOLD prediction hashes, exact interventions, source commit, Actions run and Viper revision for every arm.

These experiments test whole coherent migrations and targeted representation/scorer differences. They do not isolate every individual prior's causal contribution, and a lower score does not prove a clean model cannot reach 0.59. Unseen perturbations outside the supplied gene axis need source-vector construction and identifier/coverage checks before applying these saved transforms.

| Actions run | Source commit | Viper revision | Verified cloud files |
|---|---|---|---:|
| [36360348028](https://github.com/pvd232/rico-rebuild/actions/runs/36360348028) | `af901e22567e3e7fef55e892a45e81f574957c33` | `4a9653d5b6605d481199d92b4be331409caac01c8f816008dee0e418e6598545` | 349 |
| [36360601436](https://github.com/pvd232/rico-rebuild/actions/runs/36360601436) | `3cab27a92b071a2c5221014c2a63b86990c94bb3` | `a8ac667ec063f3195b03b8b0539f03a22c8bf20f635260a83f4e5fd658897baa` | 61 |
| [36360797584](https://github.com/pvd232/rico-rebuild/actions/runs/36360797584) | `f9774d92261514ee1c41255506f0b97ffb287ea0` | `76b082bac3a21ff13880224166378fa9614ccaa31acec2c1289f66234ae3be54` | 209 |
| [36361226459](https://github.com/pvd232/rico-rebuild/actions/runs/36361226459) | `533a9f1ec9eafcda207cecdae5c44469047e5334` | `a521fb609dd155af06599bf3f9a1cba48af8b78732c48e306fc95c9386ac4bd1` | 48 |

Evaluation truth is separately pinned to Viper revision `e7676f01836e4f1777d86a03ecfff50f723dea34beb5be55a8556ea5f5c8a862`. The exact FIT/TUNE/HOLD label-file hashes match the cloud manifest and are recorded in the candidate and every accounting row.
