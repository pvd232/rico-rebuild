# Regulatory heterogeneous MIL: implementation for architecture review

Status: input assets built; revised model code written; **no revised-model forward pass, training, checkpoint selection, or score yet**. Training is manual-dispatch only and awaits the user's architecture review. No ensembles.

The attempted dedup-only job, [36671669381](https://github.com/pvd232/rico-rebuild/actions/runs/36671669381), failed during asset setup before any training. The interval reader incorrectly unpacked all cached metadata columns as three coordinates. It now explicitly reads the first three columns; both asset builders subsequently completed on L4. The workflow now propagates failures through `tee` using Bash with `pipefail`.

## Experimental contract

The expanded split contains 1,703 FIT, 82 TUNE and 272 HOLD perturbations, covering 2,057 gene nodes. Evaluation remains the historical treated-cell population with current 5-MAD controls and the fixed 5,000-gene CP10K/log1p/global-control Pearson-delta frame. Preprocessing, teacher keys, donor order and gene axes are inherited. TUNE and HOLD have already been used for development; they are not new untouched validation evidence.

Reference scores are **0.6183633245 HOLD / 0.6612618595 TUNE** for the original regulatory pilot at student seed 123460, and **0.6188527202 / 0.6625077597** for the gene-only heterogeneous model at the same seed. The latter's three-student-seed mean is **0.6201434367 HOLD**. A future single-seed result must be compared to its matched single-seed reference.

## Computational flow

```mermaid
flowchart TD
    P["Family64 and interaction112"] --> S["Student query128"]
    D["Legal FIT responses; KNN16; GenePT64"] --> G["Gene response states64"]
    A["ABC regions and pinned K562 AG"] --> R["Element and context evidence64"]
    A --> E["Joint occupancy and cis gates"]
    G --> H["Two typed message-passing layers"]
    R --> H
    E --> H
    H --> S
    T["Frozen MIL teacher keys128"] --> M["Shared learned metric304"]
    T -. "optional cosine distillation" .-> S
    S --> M
    P --> M
    M --> O["Weighted FIT response210; decoder and control shift"]
    D --> O
```

The diagram distinguishes gene-response state from regulatory evidence. Equal dimensionality does not imply shared coordinates. The target gene node represents a **whole-transcriptome perturbation-response signature**, not that target gene's scalar expression.

## 1. Fixed biological and response inputs

| Input | Shape | Construction and role |
| --- | --- | --- |
| Biological identity | `[2057,176]` | Family64 concatenated with intact interaction112. |
| Family64 | `[2057,64]` | Frozen FIT-supervised non-interaction fusion of gene-family, CORUM and GO features; GO256 is row-normalized and includes a coverage indicator before fusion. The grouped ridge preprocessing remains fixed. |
| Interaction112 | `[2057,112]` | Pinned full physical-interaction union with its FIT RMS scalar. It is not an additional original spectral-PPI graph. |
| FIT response memory | `[1703,210]` | Frozen control-matched response coefficients. |
| Decoder | `[5000,210]` | Fixed response-basis decoder. |
| Graph response values | `[1703,64]` | Frozen response210-to64 projection and normalization inherited from the selected stack. These are response coordinates, distinct from Family64. |
| GenePT | `[2057,64]` | Pinned compressed semantic features, followed by a learned 64-to64 projection at unknown graph nodes. |
| Teacher keys | `[1703,128]` | Frozen selected MIL teacher embeddings of measured FIT responses. |

The selected teacher consumes matched-response64 cell bags, with full240 conditioning (biological176 plus Control64). Its FiLM scale and additive conditioning precede cell self-attention and attention pooling. It was trained with the selected farthest-from-mean 192-cell procedure; final donor keys use all cells. This patch does not retrain that teacher or change sampling. The original sampling cap and its biological interpretation remain an upstream method choice, not a new filter on evaluation truth.

For query perturbation `q`, a gene node `g` uses an eligible observed FIT response when available. Otherwise it uses

$$
h_g^{(0)}=\sum_{j\in\mathcal N_{16}(g)}
\operatorname{softmax}_j\!\left(\cos(F_g,F_j)/0.18\right)v_j+W_{\mathrm{GenePT}}t_g.
$$

Here `F` is Family64, `v` is response64 and `t` is GenePT64. The GenePT addition is only applied when the node response is unavailable. Query responses and the episode's withheld donors are excluded globally from observations, KNN fallback and retrieval. Training retains 20% donor withholding, including the minibatch queries. Ordinary FIT reconstruction excludes each query's own response.

## 2. Regulatory-element construction

Coordinates are GRCh38, zero-based, half-open. The cached TSS is the start of the frozen 16,384-bp gene interval plus 8,192. A published ABC region replaces a gene's synthetic TSS±1,024-bp fallback only when:

1. Its target is the same gene and its chromosome matches.
2. `isSelfPromoter` is true.
3. `start <= cached_TSS < end`.

Every published ABC link survives. Distinct alternative promoters survive. Overlap alone never merges different annotations. Exact coordinate identity defines a shared region node; target-gene links remain separate. A synthetic node is removed only after its fallback link is removed and no remaining cis link uses that node.

| Asset | Original pilot | Dedup, frozen features | Complete element/context assets |
| --- | ---: | ---: | ---: |
| Gene nodes | 2,057 | 2,057 | 2,057 |
| Region nodes | 7,378 | 5,738 | 5,738 |
| Published ABC links | 5,960 | 5,960 | 5,960 |
| Region–gene links | 8,017 | 6,377 | 6,377 |
| Occupancy links | 14,911 | 9,010 | 16,049 |
| Regions with AG coverage | 5,411 | 3,771 | 5,738 |
| Tracked regulator nodes | 55 | 55 | 55 |

There are 1,640 covered genes whose redundant synthetic promoters were removed, and 417 genes retaining a fallback. The complete graph has 15,999 implied non-self regulator–gene pairs; 15,776 are outside the curated GRN. These are candidate paths, not validated causal edges.

The dedup-only asset builder slices the parent arrays: surviving feature values, occupancy membership and normalization remain unchanged. The complete-evidence builder is a **separate data intervention** using the fresh AG cache, element-local discovery and new FIT-only AG normalizers. Their effects cannot be attributed to dedup alone.

## 3. AG evidence and normalization

The archived K562 cache uses SDK 0.9.0 and the `ALL_FOLDS` API model selector, with immutable returned-array, metadata and channel-mapping hashes. The service did not expose a model-weight hash. No new API calls are required by these builders.

AG supplies predicted reference-sequence K562 chromatin attributes, not per-perturbation response predictions or measured ChIP/ATAC observations. The published ABC DHS, H3K27ac and contact fields are separate measured-source evidence.

Each of the 5,738 surviving regions has two `[317,16]` views:

- **Element:** its actual annotation interval, pooled to 16 bins.
- **Context:** a 2,048-bp interval centered on the element, also pooled to 16 bins. This overlaps the element; it is not a disjoint flanking window.

The channels are 1 ATAC, 10 histone ChIP and 306 protein-binding ChIP tracks. Pooling uses genomic-overlap-weighted means of native values. ATAC has 1-bp native resolution; ChIP uses 128-bp bins treated as piecewise constant. The 16-bin views do not create finer ChIP localization.

Each view is normalized independently per channel:

$$
z_{rct}=\frac{\log(1+x_{rct})-\mu_c^{FIT}}
{\max(\sigma_c^{FIT},\;10^{-6},\;0.01\,\mathrm{median}_{k:\sigma_k>10^{-8}}\sigma_k^{FIT})}.
$$

FIT statistics use regions with a retained cis link to a FIT gene, over regions and bins. Shared regions may also link to evaluation genes; no evaluation response labels enter normalization. This is a graph over known gene identities, with held-out response outcomes.

The actual built context/element RMS values are **0.99182 / 0.98978**, with maximum absolute values **13.1845 / 13.2829**. No hard feature clipping is applied. Published measured-region and cis-feature normalizers remain inherited from the parent FIT assets.

The mapping keeps explicit no-modification, CRISPR-insertion and stable-expression categories. Stable expression is not relabeled as BAC tagging. Modified POLR2A target labels remain unresolved for occupancy-node identity. All 306 binding channels still enter the region evidence encoder; only 55 canonical proteins map to gene nodes for occupancy edges.

## 4. Region evidence encoder and regulatory gates

The region encoder applies Linear → SiLU → LayerNorm to each block:

| Block | Input width | Output width |
| --- | ---: | ---: |
| Element and context ATAC | 32 | 32 |
| Element and context histone | 320 | 32 |
| Element and context binding | 9,792 | 32 |
| Measured region evidence | 4 | 32 |

The measured block contains standardized log-DHS, standardized log-H3K27ac, measured-evidence availability and cCRE overlap. Concatenating the four embeddings plus AG availability gives 129 dimensions, projected to 64 with SiLU/LayerNorm. A learned positive scale starts at the FIT response64 RMS; its log is constrained to `[-7,2]`. Matching RMS is initialization control, not semantic alignment.

**Occupancy candidates.** For each of the 55 tracked proteins, average its raw channels within each element bin and take the maximum of the 16 element bins. Add an unsigned protein→region candidate when this exceeds or equals that protein's FIT-region 95th percentile, with threshold floor `1e-8`. Surrounding context cannot create occupancy edges. The percentile is a retained engineering discovery rule, not a p-value, occupancy probability or causal claim.

**Joint occupancy gate.** Four encoders consume regulator-specific element binding48 + assay masks3 + context binding48 = **99**, element/context ATAC **32**, element/context histone **320**, and measured4 + standardized log element length1 + availability1 = **6**. Their outputs are 32,16,32,16 dimensions. A joint 96→32→1 head yields `a_e`; the gate is `2 sigmoid(a_e)`.

**Joint cis gate.** A link encoder maps six normalized features to16: log distance, log measured contact, ABC score, promoter flag, contact availability and published-ABC flag. A second encoder maps the multimodal region64 to32. Their concatenation feeds 48→32→1, again followed by `2 sigmoid`.

The final linear layers of both gate heads start at zero, so gates start at one. They are applied outside neighbor softmax, preserving their effect on singleton edges. Initially deeper gate encoders receive no gradient through their zero output heads; this expected staged opening must be visible in the logs. The same support gate is shared across forward/reverse traversal, while message translations are direction-specific.

ABC determines region–target links and supplies measured contact information. AG determines new occupancy candidates and modulates regulatory support. AG does not overwrite curated activation/repression labels or infer their sign. rE2G is archived but unused; no AG K562 contact-map track was available.

## 5. Typed heterogeneous message passing

Two layers operate on a single joint graph with 12 relation types:

| Relations | Meaning and inherited construction |
| --- | --- |
| Interaction | Top4 positive interaction112 cosine neighbors; weights proportional to cosine^0.35. |
| Activation, repression, unsigned, each in two directions | 319,74,480 curated directed edges respectively, plus reverse traversal. Labels choose relation operators; repression is not implemented as a fixed negative multiplier. |
| DepMap | 63,178 directed edges from the symmetrized union of positive top20 coessentiality neighbors. DepMap24Q4 Chronos Pearson correlations across 1,178 cell lines, pairwise complete; genes require ≥90% observed lines. Runtime prior is binary, degree-normalized. It is cross-cell-line functional evidence, not K562-only expression or a causal direction. |
| Occupancy to region; region to regulator | 16,049 edges in each traversal direction. |
| Region to gene; gene to region | 6,377 cis edges in each traversal direction. |

Each relation uses two attention heads of width32. For edge `u→v` in relation `r`:

$$
\ell_{uv}^{r,h}=a_{r,h}^{\top}\operatorname{LeakyReLU}
(K_{r,h}h_u+Q_{r,h}h_v)+\log\pi_{uv}^{r},\qquad
m_v^r=\mathop{\Vert}_{h=1}^{2}\sum_u
\operatorname{softmax}_{u\to v}(\ell_{uv}^{r,h})\,g_{uv}^{r}\,V_{r,h}h_u.
$$

Gene-only relations retain their original initialization. Each cross-type relation has separate learned `64→64` value, source-key and target-query maps initialized orthogonally using named RNG streams. This explicitly learns a translation between regulatory evidence and response coordinates. Forward and reverse maps are independent. Gene and region self projections are separate; both start at identity.

A target-specific score based on the target and relation message is normalized separately within the eight established and four regulatory relations. Where both groups exist, the learned regulatory share `rho_l` starts at **0.05**; the old group receives `1-rho_l`. Where only regulatory relations exist, as at region nodes, their group receives one. Absent relations receive zero.

$$
h_v^{l+1}=(1-b_{type(v),l})S_{type(v),l}h_v^l
+b_{type(v),l}\sum_r w_{vr}^l m_v^{r,l}.
$$

The self/message blend starts at0.38 and is learned separately for gene and region targets. The 5% regulatory share is also learned separately per layer. This allocation is an initialization choice to review, not a biological constant. It occurs inside both joint layers, not in a separately trained residual graph. The shared graph-to-student64→256 projection still starts at zero.

Two layers permit regulator→region→target transfer, as well as reverse paths and self-return paths. The compiler retains exact two-hop neighborhoods without new degree caps and preserves query-specific donor exclusion. Self-return paths cannot recover an excluded measured query response, but may reinforce its fallback/GenePT state; that is a remaining architectural behavior to discuss.

## 6. Student, retrieval and loss

The root graph64 enters the student's first hidden256 alongside a learned biological176→256 map. The inherited prototype/router construction produces a normalized response128. The shared scorer scales Family64 versus interaction112 by a learned ratio, normalizes the full176 block, concatenates it with normalized response128, then applies and normalizes one learned `304×304` matrix. The same transform scores queries and frozen teacher keys. There is no biological176→64 compression in this scorer.

Softmax retrieval over legal FIT donors yields `response210 = weights @ memory`. Decoding gives5,000 matched-response gene values; the saved control-state gene shift converts these to global-control deltas. Training uses gain1, shift ridge10,000 and temperature multiplier1; inference retains gain2, shift ridge100 and multiplier0.975. This pre-existing mismatch remains common to the proposed comparisons and is not silently recalibrated here.

The student objective retains coefficient MSE×0.1, gene Pearson loss×0.2, Gram regularization×0.1, exact full-FIT variable-projection reconstruction×0.1 and reliability-weighted raw cosine teacher alignment×`lambda`. The teacher, input transforms and grouped ridge remain frozen. Family noise0.6, donor withholding, 16 epochs and the inherited learning-rate schedule remain fixed.

The next objective comparison is **the same typed model and assets, `lambda=1` versus `lambda=0`**, using the same seed and teacher keys. Removing raw alignment does not remove teacher keys from retrieval and does not create a teacher-free model. The switch is implemented; neither arm has run.

The workflow selects evidence assets independently of architecture: legacy+dedup-frozen isolates promoter removal; legacy+complete-evidence exposes the data change; typed+the-same-complete-evidence exposes the architecture package; the final typed pair changes only alignment weight. The architecture package changes translation, combination and gates together, so its score alone cannot attribute their individual effects.

## 7. Diagnostics and code review map

Post-weighting contribution gradients are omitted from relation attribution because summation broadcasts the same adjoint to all contributions, including absent ones. Logs instead retain pre-combination message gradients, relation logits, attention logits, edge messages, gate logits, parameter gradients and update norms. Presence counts and present-target statistics distinguish active from absent relations. These remain optimization diagnostics, not causal attribution.

Per-modality context/element values and gradients, channel-wise RMS and gradient-times-input, gate range/saturation, parameter-relative norms and per-loss gradient cosines are recorded. Retained tensor gradients are cleared after per-loss probes before the total backward pass, preventing probe accumulation from inflating activation gradients. Detailed probes remain at epochs1 and16; step logs cover parameter gradients throughout. Captured activation diagnostics describe a query chunk, not the entire evaluation population.

| Code | Review focus |
| --- | --- |
| [`mil_regulatory_promoters.py`](../../../../tools/mil_regulatory_promoters.py) | `select_fallback_promoters`, `build_region_topology`, frozen-feature pruning and per-gene audit. |
| [`build_mil_regulatory_evidence.py`](../../../../tools/build_mil_regulatory_evidence.py) | Coordinate joins, pinned metadata, element-only occupancy, FIT moments and tensor construction. |
| [`typed_regulatory_response_graph.py`](../../../../src/rico/domain/typed_regulatory_response_graph.py) | Encoders, joint gates, explicit cross-type maps, learned relation share and graph64 output. |
| [`regulatory_response_graph.py`](../../../../src/rico/domain/regulatory_response_graph.py) | Query-specific two-hop compiler and consistent observation/KNN exclusions. |
| [`joint_response_graph.py`](../../../../src/rico/domain/joint_response_graph.py) | Attention operator and inherited student interface. |
| [`direct_mil_regulatory_graph.py`](../../../src/rico/experiments/direct_mil_regulatory_graph.py) | Explicit asset/schema selection, objective switch and modality logging. |
| [`direct_mil_joint_hetero.py`](../../../src/rico/experiments/direct_mil_joint_hetero.py) | Shared training loop, parameter gradients and corrected attribution. |
| [`direct-mil-regulatory-graph.yml`](https://github.com/pvd232/rico-rebuild/blob/ae5d50654e1b5ca63369c7b0892a8f9dee72226f/.github/workflows/archive/direct-mil-regulatory-graph.yml) | Manual dispatch only; explicit architecture/distillation inputs; no launch on push. |

**Review decisions before training:** whether the retained95th-percentile occupancy rule is appropriate; whether the initial5% relation share is suitable; whether two message-passing steps and reversible computational edges express the intended biology; and whether to compare raw alignment on/off after holding these choices fixed. None of these implementation choices has established a new PD gain.

Assets are built at `/home/machina/rico-controlstate-stopping-experiment/direct_mil_regulatory_review/20260930/{dedup,evidence_v2}`. The accompanying receipts record exact feature hashes and coverage. Only asset construction and Python syntax checks have executed; no new model tests, forward pass, training or replay have been run.
