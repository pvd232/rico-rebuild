# Full-support response-seeded graph and matched Family64 alignment

All numerical work ran in GitHub Actions on the self-hosted NVIDIA L4. Controls, ctrl19, gene-shift path, restored 210-D response basis, donor values and student coefficient targets stayed fixed within each comparison. No production pin was replaced.


The bounded screen is complete: nine Family64 arm/seed rows and six canonical graph checkpoints. The graph add-ons do not restore performance near 0.59. Forced Family64 alignment has no repeatable HOLD gain across the three tested seeds; this is evidence against prioritizing that change, not proof that asymmetry is intrinsically necessary.

- Old mixed reference: mean HOLD 0.588573651. Shared-old Family64: 0.587605222. Shared-rebuilt Family64: 0.587368579.
- Uncapped learned graph: HOLD 0.575262055 at epoch 8 and 0.573041379 at epoch 16. Expanded original spectral operator: 0.575566817 at epoch 8 and 0.573064967 at epoch 16.
- The maximum-TUNE graph checkpoint is uncapped learned epoch 16. The higher HOLD at epoch 8 is reported without selecting it on HOLD. No three-seed confirmation or production promotion follows this small graph effect.

The graph operator’s independent literal-versus-factored check differed by at most 9.54e-7 on the checked query batches. Final saved-model prediction replay is exactly 0.0 for all 15 arm rows. Learning was active: learned message weights moved from their identity initialization, and effective donor counts stayed around 319–331 in the uncapped graph.

## Old branch: minimal Family64 alignment

The existing mixed model remains the reference. Seven archived arms were restored with pinned Viper paths and exact hashes; both teachers and all seven students reproduced exactly before two missing student-seed fits. Both complete alignment directions now have the same three student seeds.

| Configuration | Mean TUNE PD | Mean HOLD PD | HOLD change vs reference |
|---|---:|---:|---:|
| Existing mixed Family64 geometry | 0.364565431 | 0.588573651 | +0.000000000 |
| Student and similarity aligned to teacher Family64 | 0.364296309 | 0.587605222 | -0.000968429 |
| Teacher conditioning aligned to student Family64 | 0.364680717 | 0.587368579 | -0.001205072 |

The exact mean-TUNE winner is teacher-conditioning alignment, by only +0.000115286. Its mean HOLD is lower. The measurements provide no repeatable HOLD benefit from forcing either shared Family64 geometry; they do not establish a statistically certain advantage for asymmetry from only three seeds. These are two fitted transforms of the same four priors (gene-family, PPI spectral, PPI/Joung source and CORUM), with different response-population/64-D response supervision—not unrelated raw source lists. PPI112 stays identical.

This isolates biological Family64 conditioning only. The original teacher response cells, response projection and teacher objective remain old in all three configurations. It is not evidence that the whole mixed reference is population-aligned. Different student and teacher biological transforms can be an explicit design choice; their roles and dependencies must stay recorded.

| Arm | Seed | New fit this run? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | HOLD change vs paired reference |
|---|---:|---|---:|---:|---:|---:|
| Existing mixed Family64 geometry | 123460 | False | 0.365305202 | 0.588776315 | 0.588776315 | +0.000000000 |
| Existing mixed Family64 geometry | 123461 | False | 0.365397607 | 0.589047788 | 0.589047788 | +0.000000000 |
| Existing mixed Family64 geometry | 123462 | False | 0.362993484 | 0.587896850 | 0.587896850 | +0.000000000 |
| Student and similarity aligned to teacher Family64 | 123460 | False | 0.364332907 | 0.587850248 | 0.587850248 | -0.000926067 |
| Student and similarity aligned to teacher Family64 | 123461 | True | 0.364605966 | 0.586565578 | 0.586565578 | -0.002482211 |
| Student and similarity aligned to teacher Family64 | 123462 | True | 0.363950055 | 0.588399841 | 0.588399841 | +0.000502991 |
| Teacher conditioning aligned to student Family64 | 123460 | False | 0.366489743 | 0.589432728 | 0.589432728 | +0.000656413 |
| Teacher conditioning aligned to student Family64 | 123461 | False | 0.364504920 | 0.587145936 | 0.587145936 | -0.001901853 |
| Teacher conditioning aligned to student Family64 | 123462 | False | 0.363047489 | 0.585527074 | 0.585527074 | -0.002369775 |

## Full-support graph: preserved mechanism and explicit adaptations

The earlier successful KNN–PPI–GNN supplied FIT-response context to the student. This probe preserves KNN16 at temperature 0.18, uncentered FIT coefficient SVD64 followed by coordinate standardization, two residual message steps, shared learned 64×64 message weights, initial mix 0.38, observed FIT-neighbor clamping and complete direct exclusion of each FIT query’s own response. Graph 64-D output is appended to the student with zero initial input weights.

The clean reference shared 176-D identity remains unchanged in the student base input, teacher biological conditioning and donor-similarity score. Teacher response input, keys and weights remain fixed. Current aligned train/inference scoring T=0.2 / family weight=4 is retained. The graph response context is an intentional extra student input, not an alternate untracked Family64.

| Item | Implementation |
|---|---|
| Physical support | All globally resolved BioGRID/IntAct/HuRI/APID/ComPPI physical edges, binary union, no top-k pruning or target-only restriction |
| Retained graph | 20,138 nodes; 18,081 outside target rows; 2,213,544 directed incidences |
| Message weighting | Uniform over actual physical neighbors; replaces old top-4 spectral-cosine graph |
| Context KNN identity | Same saved nongraph 64-D response ridge applied to globally mapped raw HGNC/Pfam/localization/Reactome annotations |
| Sequence limitation | Pinned verified ESM features at 2,057 target genes only; external context nodes explicitly sequence-missing |
| Other priors | GO/CORUM/GRN remain in the frozen shared 176-D identity; they are not separate learned message channels here |
| Source reuse | PPI appears in the base graph profile and the auxiliary message route; deduplication deferred explicitly |
| Method claim | Old residual response-seeded graph operator, not a new TxPert/Exphormer experiment |

The target primitive features and target 64-D response ridge identities match the clean reference exactly. Global context uses the identical saved affine transforms. No external response labels initialize nodes. Query-specific seed construction removes the FIT root response from every KNN seed and every observed-node anchor across the entire graph. The already fitted response-supervised identity/frame remain FIT-trained; this is not full cross-fitting of all upstream supervision.

Fixed-message and learned-message arms have the same student training and graph inputs; only message weight/mix learning differs. Checkpoints 8/16 were frozen on TUNE before HOLD evaluation.

| Arm | Epoch | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | HOLD change vs selected clean epoch 8 | HOLD change vs same-epoch clean |
|---|---:|---:|---:|---:|---:|---:|
| Clean reference | 8 | 0.356985015 | 0.574781731 | 0.574781731 | +0.000000000 | +0.000000000 |
| Clean reference | 16 | 0.356314885 | 0.572634269 | 0.572634269 | -0.002147462 | +0.000000000 |
| fixed_message | 8 | 0.357213800 | 0.575339994 | 0.575339994 | +0.000558263 | +0.000558263 |
| fixed_message | 16 | 0.357478280 | 0.573247710 | 0.573247710 | -0.001534021 | +0.000613441 |
| learned_message | 8 | 0.357214590 | 0.575262055 | 0.575262055 | +0.000480324 | +0.000480324 |
| learned_message | 16 | 0.357574172 | 0.573041379 | 0.573041379 | -0.001740351 | +0.000407111 |

Canonical TUNE-selected graph checkpoint: **learned_message_e16_s123460**.
The clean graph reference’s three-seed mean HOLD is 0.575719779. New canonical-seed results must not be presented as new three-seed means. The old-branch 0.588573651 mean belongs to a different teacher/descriptor stack and is not a matched graph ablation.

No additional Step03 calibration is introduced in either probe, so Step02 and Step03 columns coincide. Current scoring truth is historical_treated_current_controls_v1. These are matched local interventions, not isolated increments against the original 0.574751 result under its older population contract.

## Original spectral-neighbor operator on the expanded context

The uncapped physical topology changes a detail of the successful older graph. A final bounded probe therefore preserves the original top-4 cosine neighbors of PPI spectral128, positive cosine power0.35, and row normalization, on the pinned corrected 17,281-gene context universe. It retains all 15,224 context genes outside the 2,057 targets. The neighborhood cap is deliberately retained in this arm; it must not be described as uncapped. The 20,138-gene physical test above addresses that separate question.

The corrected spectral array is reused as a hash-verified derivative of the pinned globally mapped raw-source graph, Viper revision e4b07ba4132bb7814f74832cb7fb6596733ae6e598e54746476297b269ca72f4. Its exact SHA256, context catalog, implementation manifest and source receipt accompany the run. The recorded expanded graph source union includes ComplexPortal; deduplication remains deferred. This is not an unverified biological-embedding cache.

The response seeds, same fitted nongraph KNN identity, teacher, shared 176-D input, controls, targets/decoder, initialization, aligned scorer and optimizer remain as in the physical graph probe. Topology, source graph universe and the spectral graph construction differ. Sequence features remain unavailable outside target genes. This was a sequential compatibility probe: the earlier uncapped HOLD results were already known, but these new predictions were frozen using TUNE before their HOLD evaluation.

| Spectral graph arm | Epoch | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | HOLD change vs selected clean epoch 8 | HOLD change vs same-epoch clean |
|---|---:|---:|---:|---:|---:|---:|
| Learned spectral top4 | 8 | 0.356727844 | 0.575566817 | 0.575566817 | +0.000785087 | +0.000785087 |
| Learned spectral top4 | 16 | 0.356751536 | 0.573064967 | 0.573064967 | -0.001716764 | +0.000430698 |

TUNE-selected checkpoint within the spectral probe: **learned_message_e16_s123460**. Both spectral checkpoints trail the clean reference on TUNE. All graph results in this report use canonical seed 123460; the Family64 table uses three-seed means.

The existing mixed Family64 reference remains an explicitly asymmetric reference, not a newly certified fully population-aligned production stack. This tranche changes no production selection or pin.

## Reproducibility and legality

Every completed arm records checkpoint/prediction hashes, source commit/run, input hashes, TUNE config, coefficient row correlations, FIT teacher alignment, identity/student rank and pair cosine, query-only HOLD, donor entropy/effective support/concentration and separate response/family logit diagnostics. New fits include per-epoch FIT/TUNE loss terms. Privileged TUNE teacher alignment is unavailable rather than fabricated.

FIT fitting: yes. TUNE selection only: yes. FIT+TUNE refit: no. New HOLD truth read before prediction freeze: no. Previously frozen archived HOLD receipts are transparently reused.

| Probe | GitHub Actions | Executed source | Viper revision | Verified files |
|---|---|---|---|---:|
| Family64 alignment | [36362694967](https://github.com/pvd232/rico-rebuild/actions/runs/36362694967) | `42933ef07307550653ff2352b39175dd587bca45` | `3751cb612642daa27b1784b69c2b73f546ee38269335fc0ea8e17e246c55f4b1` | 80 |
| Full-support graph | [36362795476](https://github.com/pvd232/rico-rebuild/actions/runs/36362795476) | `fbb42268b44ef9b3b3bdbc6407b8ed4ea5ab3c13` | `59ac8bf5568f7a4d3584d717eff9f9cc6c304c92d30978e95a2133926f4829a9` | 340 |
| Original spectral operator | [36363437470](https://github.com/pvd232/rico-rebuild/actions/runs/36363437470) | `b05ad756b07b99250c526a421c8f8340d0cdeaee` | `cabe24951b385911299f649ac612c284125df50de5b5b689f9678f8c3af8f0c4` | 337 |

Fresh-process prediction replay error is 0.0 for every arm. Alignment also replays both teacher key arrays exactly. Graph verification includes target-source/identity parity, direct FIT self-exclusion and independent literal-versus-factored two-hop operator checks; deployment replays the hashed saved graph statistics. Full raw-graph construction is not claimed to have been rerun during the final fresh-process check.

Complete alignment receipts: [family_alignment/36362694967-1](../../../reports/direct_mil_gap/family_alignment/36362694967-1). Complete graph receipts: [full_support_knn/36362795476-1](../../../reports/direct_mil_gap/full_support_knn/36362795476-1).

Receipt wording correction: the spectral run inherited the phrase `full physical edge support` in one verifier-description field. That phrase is incorrect for the top-4 spectral arm; `support.json` and `protocol.json` correctly record its cap and context universe. The original archive is preserved, with `receipt_errata.json` correcting the description. The numerical replay checks and zero-error result are unchanged. Future code now uses a module-specific description.

Complete spectral graph receipts: [full_context_legacy_graph/36363437470-1](../../../reports/direct_mil_gap/full_context_legacy_graph/36363437470-1).
