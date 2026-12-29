# Learned response proxies from the unified biological heterograph

Date: 2026-10-04. Experiment seed: 123464. Parent implementation: `db22e34553254274a8316de5e6bc062354ab29fa`. Status: completed; both parallel Actions jobs and post-run reviews passed. [Results](LEARNED_PROXY_RESULTS.md). This document describes the actual implementation, including inherited components.

## Question and comparison

Can a response-supervised similarity learned from the biological graph recover predictive performance lost when the student-side Family64 representation and its response-informed proxy kernel were replaced?

The promoted baseline selected TUNE 0.6646036563 and scored HOLD 0.6210926288. The pure unified graph at width176 selected TUNE 0.6394668798 and scored HOLD 0.5972140087. Increasing width from64 to176 did not recover the gap. The graph replacement changed both direct student features and proxy construction; their causal contributions remain unmeasured.

| Arm | Direct biological input | Response proxy | New supervision |
|---|---|---|---|
| `fixed` | Existing unified graph, width176 | Frozen annotation cosine; top16, softmax temperature0.18 | Proxy error measured only |
| `learned` | Same graph and initialization | Learned graph cosine; all eligible FIT donors, temperature0.18 | 0.1 × masked response64 MSE |

This tests the combined learned-proxy intervention: learnable similarity, dense donor support, and reconstruction supervision. It does not isolate those three changes individually. Both arms have the same registered head and initial state; the unused fixed-arm head has no gradients or AdamW updates.

No Family64 bypass or Family64-derived distillation objective is added. The pre-existing teacher alignment objective and teacher/control inputs remain unchanged to match the previous experiment. Existing internal graph self-state updates remain unchanged; no new residual recovery branch is introduced.

## Historical information and its replacement

The historical Family64 is a supervised ridge prediction from FIT-standardized prior blocks (`gene_family`, CORUM, GO257) to centered, whitened response-SVD64 targets. The mixed `gene_family` raw block contained 9 superclass flags, 676 HGNC groups, 2,048 identity hashes, 973 GO cellular-component terms, 1,279 molecular-function terms, 3,372 biological-process terms, and 453 UniProt keywords. Its per-gene feature cap could drop individual memberships.

The earlier CORUM removal subtracted its ridge contribution from the direct student Family64 only. Proxy selection still used the complete Family64. That distinction matters when interpreting the baseline.

The consolidated graph instead has all 5,628 frozen GO terms (1,279 MF, 3,372 BP, 977 CC), 676 HGNC groups keyed by stable group IDs, and 453 UniProt keywords. Memberships come from the frozen HGNC/UniProt source records. Four ubiquitous CC terms omitted by the old mixed block are restored. There is no GO-ancestor expansion, per-gene128 cap, superclass node, or identity-hash feature. GO aspect memberships are separate typed relations. PPI uses the existing six within-universe weighted adjacency sources and18 per-gene attributes. No fresh annotation download or topology rebuild occurs in this sprint.

Code: [Family64 fitting](tools/full_basis_dependencies.py), [CORUM component removal](tools/prepare_corum_isolation.py), [unified input compiler](tools/prepare_unified_graph.py), [previous graph methods](UNIFIED_GRAPH_METHODS.md).

## What the supervised linear representation was doing

Let X be the FIT-preprocessed concatenated prior matrix, C the FIT response coefficient matrix, and T the64-column centered/whitened SVD target. The historical fit solves an affine ridge problem:

$$\min_{B,b}\|XB+\mathbf1b^\top-T\|_F^2+\operatorname{tr}(B^\top\Lambda B),$$

with source penalties encoded in diagonal Λ (100,000 times the configured source penalty in the frozen builder). Its predictions are then FIT-standardized. Thus Family64 supplies a response-supervised geometry, even though its inference inputs are biological priors. It is not an independently observed biological modality.

The baseline used that geometry both for direct student conditioning and for selecting response-proxy neighbors. Our previous unified graph replaced the first consumer with learned G, while the second consumer received fixed annotation cosine. The new experiment supplies response supervision directly to the second function. It does not ask the graph to reproduce the old ridge output or neighbor assignments.

Graph expressiveness alone does not imply the old mapping is recovered: the consolidated inputs omit hashes/superclasses, graph aggregation and normalization differ, and final response prediction previously could not train the fixed proxy kernel. This experiment specifically repairs that last restriction; the other differences remain.

## Objects, axes, and dimensions

Let i index the2,057 gene nodes, j index the1,703 FIT donor rows, q denote a query gene, and r index a typed relation. Let H be the episode's hidden FIT row set; D its complement. TUNE has82 identities and HOLD272. d=176 is the biological state width, k=64 the proxy similarity/response width, and c=128 the retrieval-query width. Similarity coordinates and response coordinates have the same width but different meanings.

| Object | Shape | Source |
|---|---:|---|
| Gene nodes | 2,057 | Fixed gene universe |
| Region nodes | 5,738 | Existing regulatory evidence |
| Annotation nodes | 6,757 | HGNC676 + GO5,628 + keywords453 |
| All biological states | `[14,552,176]` | Three typed graph updates |
| Gene states G | `[2,057,176]` | Gene slice of graph output |
| GenePT features | `[2,057,64]` | Frozen text features |
| PPI attributes | `[2,057,18]` | Existing FIT-standardized attributes |
| Encoded regions | `[5,738,64]` | Existing outcome-free evidence encoder |
| Similarity embeddings U | `[2,057,64]` | Learned head on G |
| Logits S | `[2,057,1,703]` | Gene-to-FIT cosine /0.18 |
| Observed response values V | `[1,703,64]` | Frozen actual FIT response coordinates |
| Masked proxy numerator T | `[2,057,64]` | Weighted observed responses |
| Masked proxy denominator z | `[2,057,1]` | Sum of eligible weights |
| Query response context R | `[B,64]` | Existing query-specific response graph |
| Student first hidden state | `[B,256]` | Biological and response projections |
| Student query Q | `[B,128]` | Final normalized query projection |
| Retrieval representation | `[B,304]` | Q128 concatenated with G176 |
| Learned retrieval matrix | `[304,304]` | Existing metric learning |

V comes from the FIT response coefficients' uncentered, unwhitened SVD64, followed by per-coordinate FIT standardization. It is distinct from the centered/whitened target used to train historical Family64. The final response decoder uses the existing128-column response basis; the proxy64 frame does not replace that decoder.

## End-to-end computation

```mermaid
flowchart TD
    A["GO, HGNC, keywords, PPI, regulatory evidence"] --> B["Biological heterograph G: 2057 × 176"]
    B --> C["Similarity head U: 2057 × 64"]
    C --> D["Eligible donor weights: 2057 × 1703"]
    V["Observed FIT responses V: 1703 × 64"] --> E["Masked response proxies: 2057 × 64"]
    D --> E
    E --> F["Existing response-context graph R: B × 64"]
    V --> F
    B --> F
    B --> J["Student query: B × 128"]
    F --> J
    B --> K["Retrieval and existing response decoder"]
    J --> K
```

The V→F edge supplies actual values only for eligible observed genes. Query and hidden donor values are replaced by proxies. Biological states also enter this response graph through the existing176→64 seed projection. The new proxy head changes numerical seeds; the query-specific graph topology remains fixed.

### Biological encoder

Gene initial states combine projected GenePT64, projected PPI18, and a shared gene-type vector. Region states project the existing64D evidence encoding. Annotation states are learned `[6757,176]` parameters. There are27 typed relations:10 annotation directions, six PPI sources, and11 existing regulatory relations.

For layer l:

$$M^{(l)}=\sum_r A_r H^{(l)} W_r^{(l)},\qquad H^{(l+1)}=\operatorname{LayerNorm}\left(H^{(l)}+\operatorname{SiLU}(M^{(l)}/C)\right).$$

Here A_r is the fixed source-to-destination adjacency, W_r is176×176, and C is the number of active relation types at each destination (clamped to1). Adjacency rows use division by max(1,sum of weights), preserving weak-evidence attenuation. These inherited internal self-state updates are present in both arms. G is the gene slice after three rounds. Current-task response values never enter this computation as input features.

Code: [UnifiedBiologicalGraph](src/rico/domain/shared_program/unified.py), [archive/evidence/response graph](src/rico/domain/resident_regulatory_graph.py).

### What the fixed comparator computes

For each membership type t in {HGNC, GO-MF, GO-BP, GO-CC, keyword}, the compiler constructs a binary incidence row a_it and normalizes it to unit length when nonempty. It concatenates the five type blocks, normalizes the resulting row again, and takes gene-to-FIT dot products. Thus populated annotation types receive balanced contributions; genes with many GO terms do not automatically dominate through raw membership count. The fixed arm selects the16 best eligible donors and applies softmax(similarity/0.18).

The eleven retained relation names are `activation_up`, `activation_down`, `repression_up`, `repression_down`, `unsigned_up`, `unsigned_down`, `depmap`, `occupancy_to_region`, `region_to_regulator`, `region_to_gene`, and `gene_to_region`. Their compiled edges are recovered from the existing query graphs. The six explicit PPI sources replace the old untyped `interaction` relation in the biological graph; the old response-context interaction channel remains disabled. The graph retains the previously prepared external evidence. Here “outcome-free” means current-task FIT/TUNE/HOLD response values are absent from its node inputs.

### Learned similarities and proxy values

The similarity head is Linear176→128, SiLU, Linear128→64, followed by row L2 normalization:

$$u_i=\operatorname{normalize}(W_2\operatorname{SiLU}(W_1g_i+b_1)+b_2),\qquad s_{ij}=u_i^\top u_{f(j)}/0.18.$$

f maps FIT donor row j to its gene-node index. For a query q, eligible donors exclude H and q itself whenever q is a FIT gene:

$$p_i^{(q)}=\frac{\sum_{j\in D,\, f(j)\ne q}\exp(s_{ij})v_j}{\sum_{j\in D,\,f(j)\ne q}\exp(s_{ij})}.$$

Every eligible donor receives a differentiable weight. Proxies remain convex combinations of observed response64 values; they cannot independently extrapolate beyond that convex hull. The existing downstream graph/student/decoder can transform those proxy features.

Code: [GraphProxyHead, statistics, dense_proxy](src/rico/domain/shared_program/learned_proxy.py).

### Efficient query exclusion: derivation

Construct w_ij=exp(s_ij−max_k s_ik) for eligible donors and exactly zero for hidden donors. The row shift cancels in the ratio. Compute once per hidden mask:

$$T_i=\sum_{j\in D}w_{ij}v_j,\qquad z_i=\sum_{j\in D}w_{ij}.$$

For a FIT query with row t that remains in D:

$$p_i^{(q)}=\frac{T_i-w_{it}v_t}{z_i-w_{it}}.$$

For hidden queries and non-FIT queries, the excluded weight is zero. Hidden values are explicitly zeroed before the matrix product, so even NaNs in excluded values cannot propagate through0×NaN. This is algebraically the explicit masked softmax, subject to float32 rounding for leave-one-out subtraction. CUDA gates compare both outputs and gradients against an explicit independently masked reference. Denominators must be positive.

This needs a full `[2057,1703]` weight matrix (~14MB float32), a `[2057,64]` numerator, and a denominator vector for each mask. It avoids the roughly1.8GB `[128,2057,1703]` attention tensor before autograd. Cached statistics exist only for one objective/evaluation and are deleted before the next parameter update.

### Entry to the student

The actual code retains the two existing linear modules:

$$h_q=W_Gg_q+b+W_RR_q,\quad W_G\in\mathbb R^{256\times176},\quad W_R\in\mathbb R^{256\times64}.$$

This is exactly a240→256 projection of `[g_q;R_q]` with W=[W_G W_R]. It preserves parameter names and initialization; no new feature bypass is introduced. The remainder is SiLU, LayerNorm256, Linear256→256, SiLU, Linear256→128, then L2 normalization. Training retains existing biological-feature noise (0.6×FIT standard deviation); the clean G supplies proxy similarities.

Retrieval concatenates separately normalized Q128 and G176, applies the304×304 metric, and normalizes again. The existing retrieval, program activity, control shift, and response decoder then produce output-gene predictions.

Code: [ResponseContextEncoder](src/rico/domain/shared_program/graph.py), [preactivation](src/rico/domain/resident_regulatory_graph.py), [query](src/rico/domain/shared_program/query.py), [UnifiedMetricStudent](src/rico/domain/shared_program/unified.py).

## Training objective and gradient derivation

The new loss uses every hidden FIT row in an episode:

$$L_{proxy}=\frac{1}{64|H|}\sum_{i\in H}\|p_{f(i)}-v_i\|_2^2,\qquad L=L_{existing}+0.1L_{proxy}.$$

The target v_i is detached. H is excluded from all donor sums for this loss and for the masked prediction queries. Both arms report this MSE plus the MSE of the eligible-donor mean. Only the learned arm adds proxy MSE to its optimizer objective. The coefficient0.1 is fixed before observing results.

For a single target, let a_j=softmax(s)_j and p=Σ_j a_jv_j. Then

$$\frac{\partial p}{\partial s_j}=a_j(v_j-p),\qquad \frac{\partial\|p-v\|^2/64}{\partial s_j}=\frac{2a_j}{64}(p-v)^\top(v_j-p).$$

A donor's score is rewarded when moving toward its response reduces reconstruction error. Gradients continue through cosine similarity, the MLP, and G. The existing prediction objective also backpropagates through the response-context graph into these same weights. CUDA verification checks both paths independently.

```mermaid
flowchart TD
    G["Biological graph parameters"] --> S["Similarity scores"]
    S --> P["Masked weighted response proxies"]
    P --> A["Masked FIT response MSE"]
    T["Hidden FIT values: targets only"] --> A
    P --> R["Response context and student"]
    R --> L["Existing prediction objective"]
    A --> U["One joint optimizer update"]
    L --> U
```

The existing objective contains coefficient reconstruction (0.1), gene-response correlation (0.2), metric regularization (0.1), teacher-query alignment, and full-FIT VarPro reconstruction (0.1). The full-FIT auxiliary graph excludes each owning query's response but uses other FIT observations; it retains its prior masking policy. Episode-wide H exclusion applies to the masked prediction and new proxy-reconstruction paths. This auxiliary reconstruction is a training loss, not an honest cross-fitted accuracy estimate.

Code: [predictor_pass](src/rico/domain/shared_program/training.py), [existing objective](src/rico/domain/shared_program/objective.py), [proxy reconstruction](src/rico/domain/shared_program/learned_proxy.py).

## GPU execution and why there are still query groups

All source tensors, graph operators, response values, and teacher cell pool stay on each GPU. Every objective computes all14,552 biological states, the full2,057×1,703 similarity matrix, and the full 1,703-row auxiliary student reconstruction. There is no CPU data-loader stream for these inputs.

The existing optimizer schedule groups128 query genes per update. It hides those queries plus random FIT rows until max(query count,ceil(0.2×1703))=341 responses are unavailable. Treating all 1,703 queries as one such episode would hide every donor. Full-batch training is possible with different per-query masks, but would change the masking and optimizer-update schedule as well as the proxy intervention. This experiment preserves those statistical choices.

Query-specific response graphs retain GPU execution packs of64; teacher and program paths retain their existing chunking/checkpointing. These packs are distinct from data residency. The GPU gate records actual complete-objective peak allocation and timing; a full-pack memory probe separately determines whether concatenating all query graphs is practical. The two GPUs execute independent matched arms concurrently, avoiding distributed synchronization overhead.

## Selection, review, and score-first operation

Both arms start from fresh weights, share seed123464 and initialization/calibration, retain the25 initial teacher epochs and one teacher refresh per predictor pass, and use the same minibatch/hiding streams. TUNE selects checkpoints. Stopping retains the existing ceiling32/LR schedule, no minimum passes, plateau patience3 and negative-margin rule. HOLD is read for scoring only after checkpoint selection.

The runner prints per-pass TUNE, best TUNE, delta from baseline, proxy MSE, eligible-mean MSE, head gradient norm, pass time, and elapsed time. It saves selected model, prediction arrays, input hashes, configuration, and training history locally. GitHub Actions receives compact score receipts. This sprint makes no Viper calls or cloud artifact uploads. A successful candidate can be fully published afterward.

Code: [runner](tools/run_learned_proxy.py), [CUDA review gates](tools/check_learned_proxy_cuda.py), [workflow](https://github.com/pvd232/rico-rebuild/blob/ae5d50654e1b5ca63369c7b0892a8f9dee72226f/.github/workflows/archive/run-learned-proxy.yml), [code review](LEARNED_PROXY_CODE_REVIEW.md).

Improved proxy reconstruction with no final-score improvement would suggest the downstream use of proxies remains limiting. Improvement in both would support the proxy mechanism as a contributor to the previous drop. A single seed cannot establish robustness; HOLD is descriptive and never selects this run.

## Measured prelaunch GPU checks

The learned-arm CUDA gate passed in 24.1 seconds. Complete-objective peak allocated memory was 13,407,639,552 bytes; the checked forward/backward took 2.02 seconds. Explicit masked proxy and gradient maximum differences were 2.09e-7 and 2.38e-7. After one optimizer update the final-objective proxy-head gradient L1 sum was 0.09770.

The full 1,703-query pack contains 1,654,326 duplicated query-context node instances and 3,710,366 first-layer edges. One relation projection tensor alone needs 10.16GB. No-grad inference fit, peaking at 20.40GB; the autograd probe failed when another 9.47GiB allocation was needed with 4.69GiB free. This is why the experiment retains query-graph execution chunks while keeping all input data and the full biological graph resident. Probe receipts are committed alongside the code.

## Frozen input receipts

Input manifest SHA256: `95e5d26111d71fe061551acb47bbb532d3ab71eba7c7cef28916cce96e85f924`. The [input manifest](archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/learned_proxy_input_manifest.json) and [graph/source receipt](archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/learned_proxy_graph_receipt.json) record the exact prepared files, source hashes, annotation coverage, and typed relation edge counts reused in both arms. The existing frozen inputs already have prior preservation; this sprint performs no new Viper publication.
