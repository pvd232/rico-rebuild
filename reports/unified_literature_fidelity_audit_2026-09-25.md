# Unified encoder literature fidelity audit

Audit scope: executed `direct_mil_unified_encoder_panel.py` and `direct_mil_unified_assets.py`, supplied TxPert v1, AdaPert, STRAND, graph-encoder specification, and the current official `valence-labs/TxPert` source. No training or code changes were performed for this audit.

## Finding

The campaign evaluated a custom one-layer feature-to-MIL-retrieval adapter. It did **not** evaluate either TxPert's winning unseen-single-perturbation architecture or AdaPert's principal proposed mechanisms. Inferior scores therefore do not establish that the literature's graph representation approach fails on this benchmark. They establish that this particular replacement of the legacy identity stack failed under its fixed downstream objective and budget.

## What actually ran

Each modality was FIT-normalized and passed through its own `D→128→64` GELU/LayerNorm MLP. Masked blocks and presence indicators were concatenated and fused to 128 dimensions. Each graph relation applied a single-head, single-layer GATv2, including a self edge. A channel softmax combined projected relation messages, followed by a 128-dimensional MLP. The fused pre-graph representation had no explicit skip path to the final graph output.

Only 2,057 perturbation targets were graph nodes. Graph output `z` was passed through the existing DirectMILStudent, and its cosine was also added directly to retrieval logits:

`logit(p,j) = 5 cos(student(z_p), teacher_key_j) + 4 cos(z_p,z_j)`.

Softmax weights mixed fixed FIT response coefficients. The teacher, donor responses, response decoder, and control-state correction were frozen. Training minimized coefficient MSE + 0.2 coefficient correlation loss + student/teacher cosine loss. FIT self-donation was excluded. Thus this was end-to-end training of the new student identity, not end-to-end joint training of the whole response predictor.

AG raw tracks were flattened into dense per-modality MLP inputs. These are predicted assay-output tracks, not pretrained latent sequence tokens. The full AG model's number of parameters and absence of spatial weight sharing matter independently of whether the raw data contain useful signal.

## TxPert: verified differences and matches

| Component | Supplied paper / official implementation | Executed campaign |
|---|---|---|
| Best model for unseen single perturbations | Exphormer-MG, paper §§2.3/2.7, Appendix A | GAT-Hybrid-inspired channel fusion |
| Depth and heads | Public GAT and Exphormer-MG configs: 4 layers, 2 heads, hidden128 | 1 layer, 1 head, hidden128 |
| Feature retention | GAT `skip_cat` concatenates every layer input with its graph output | Self edge competes in attention; no explicit skip from initial fused node |
| Regularization | GAT dropout0.2 each layer and output; Exphormer-MG dropout0.1; decoder dropout0.2 | No encoder/GAT dropout |
| Initial features | Learned per-node embedding table | Shared MLP transforms of external descriptors |
| Main graph mixing | Exphormer-MG unions graphs with degree3 expander edges and multi-hot provenance | Separate relation GATs, final channel averaging; no expander paths |
| Graph selection | Public configs restrict to perturbations and take top20 incoming edges per relation | Target-restricted PPI union; GO top50-derived links; relation-specific custom preprocessing |
| Predictor | Joint control encoder plus perturbation latent, jointly learned gene-expression decoder | Fixed teacher/donor retrieval and response decoder |
| Loss | Public configs use expression MSE (`mse_weight=1`) | Coefficient MSE + correlation + teacher cosine |

Depth is not cosmetic here. TxPert §2.6 and Fig.13 explicitly compare four-layer versus one-layer GAT and find one-layer performance more vulnerable to edge removal. The authors interpret the difference as loss of alternative multihop paths.

The graph-universe claim needs precision: Appendix A permits additional context genes and the user's design specifies roughly 11,000 context genes, but the **shipped official K562 configs explicitly use `reduce2perts:true`**. `graphmodule.py` maps both edge endpoints through `pert2id`, drops unmapped edges, and sets node count to the perturbation count. Restricting nodes is therefore a deviation from the user's context-rich design, not by itself a proven deviation from the shipped TxPert benchmark.

The channel scoring formula also deserves precision. The supplied paper p22 prints `a^T σ([W h_i^0 || W h_i^r])`, and the official hybrid wrapper computes activated channel scores plus a shared query score before channel softmax. Since activation is coordinatewise, the self/query contribution is additive and common to all channels, so it cancels. The executed model inherits this cancellation; it is **not** an implementation deviation from these sources. Channel weights can still vary across nodes because channel messages vary. Correcting this to true query-message interaction would be a new architectural choice and must be labelled accordingly.

Public code has AdamW and optional warmup/scheduler support. Defaults are lr0.001 and weight_decay0. Shipped configs are inference configs and do not establish the exact training epoch count or early-stop patience of the paper. AdaPert's Table8 separately lists a TxPert-baseline search over 100/200 epochs, patience20/30, 2/3/4 layers, and LR scheduling. Those are not evidence of original TxPert's exact training recipe.

The best original TxPert model also uses proprietary PxMap and TxMap. The public Exphormer-MG release uses STRING plus GO. DepMap coessentiality and a Joung-derived GRN are useful candidate alternatives requested by the user, but they are not the same graphs as the original four-graph model.

## AdaPert: main mechanisms absent

AdaPert §3.3 starts with one-hot node identity and a learned neighbor-mean structural encoder. GenePT provides a **perturbation query**, projected into the structural space. Each candidate node is scored by an MLP that mixes its structural vector with that query; Gumbel-softmax and thresholding select nodes; the selected structural vectors are summed into a perturbation-specific context. Our GenePT feature initialization implements none of selection, query-conditioned contexts, or selected-node pooling.

AdaPert §3.4 adds two explicit training mechanisms to expression reconstruction: a Huber penalty on changes of non-DEGs, and cosine alignment of the context against projected signed DEG effects. DEG masks are derived from training responses. Both were absent from the executed campaign. Teacher-key alignment is a different objective, not a substitute established by the paper.

AdaPert Table1 reports K562 Pearson-Delta0.619 versus TxPert0.580. Its Table4 uses 734/82/272 train/validation/test perturbations and 5,000 HVGs, while this campaign uses 1,427/357/273. The table's standard deviations are **across test perturbations**, whereas this campaign's compact table reports variation across three model seeds. Neither score differences nor SDs should be treated as directly matched experiments.

AdaPert describes an HVG-filtered 4,509-node STRING graph, top10/top20 filtering; Table8 also lists `Reduce to perturbations=True` for its TxPert baseline. These refer to different documented components, so do not infer a single unambiguous node-universe setting for every model from one table.

## STRAND and AlphaGenome

STRAND §§3.1–3.4 uses pretrained Flashzoi/Borzoi backbone **token embeddings** over 524,288bp, with 128bp bins. A perturbation mask defines a local query, then cross-attention retrieves wider sequence context with positional bias. Its downstream model uses a pretrained RNA representation, OT-paired controls, conditional latent transport, a learned expression decoder, and representation/reconstruction losses.

Feeding flattened 16kb AlphaGenome output tracks to an MLP is not a reproduction of this representation or learning procedure. Retaining all assay coordinates does not imply retention of the pretrained backbone's latent representation, nor does a dense MLP supply its positional structure or parameter sharing.

STRAND is also not a direct Pearson-Delta superiority example for this setting: supplied Appendix TableS6 gives K562 zero-shot DeltaPearson0.21, while its perturbation-mean baseline has0.55. Appendix F.2 defines that DeltaPearson on absolute effect magnitudes. Its headline rank aggregates several metrics. Do not compare those values directly with the signed Pearson-Delta used here.

## What the failure can and cannot support

The trial changes representation, graph operator/depth, regularization, node-feature learning, and task adaptation together while retaining the old retrieval architecture. It cannot isolate which change caused the gap. Better graph arms relative to matched MLP arms would be positive evidence that graph propagation helps within this implementation, despite losing to the legacy system. More training can be justified only by the observed learning curves, not by assuming every failed arm is undertrained. A high train score with poor TUNE is evidence for a generalization failure; both poor with continuing improvement instead implicates optimization/capacity/budget. Parameter count alone is not proof of overfitting.

A scientifically useful correction is to reproduce a canonical operator and loss on the exact frozen splits, then change one component at a time. The defensible baseline is the published four-layer two-head skip-connected GAT with its normal training/regularization and matched control/expression decoder, or the published Exphormer-MG if claiming the main TxPert model. Adding GenePT/AG must be an explicit ablation, rather than replacing both canonical learned-node identity and the decoder in the initial reproduction.

## Official source receipt

All fetched from `valence-labs/TxPert`, ref `main`, on 2026-09-25; hashes below are Git blob SHA values returned by GitHub.

| File | Blob SHA |
|---|---|
| `configs/config-gat.yaml` | `8e6fbdd09f2b2e23ddcf52eaf48ad16e19d9e394` |
| `configs/config-exphormer-mg.yaml` | `2908e05a7dbc9959a2a07454521b05f42077e1ff` |
| `gspp/models/pert_models/basic_gnn.py` | `6c95a3b6b871947a85dc6f3eabe0039b9b3eecf1` |
| `gspp/models/pert_models/hybrid_wrapper.py` | `e831b1eb97fb1ee4def0b4457c058d93f7936a0b` |
| `gspp/data/graphmodule.py` | `7dc70e4d534ec6504fa33bb774d16d6e112b971d` |
| `gspp/models/txpert.py` | `a34c5708a2efed171b4ad4b0a9ac6ca2393294c1` |
| `gspp/predictor.py` | `5d6b975f10b64be3998579a546cbf9f5e8269e29` |
| `gspp/models/basal_state_models/mlp.py` | `bc075ceda6778da9fde14e11c151784ecf17a45e` |
| `README.md` | `3ded9965ae64797efec347c74f04e73fb0459ed9` |
