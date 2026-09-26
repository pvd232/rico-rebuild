# AdaPert first: executable reconstruction contract

## Execution order and score boundary

This continuation runs AdaPert, then TxPert, then an AdaPert + heterogeneous-encoder fusion. The first phase uses the released K562 cells/split, whose counts match AdaPert v2 Table 3, but exact data identity with the AdaPert authors is not established. The author-native score is a reproduction diagnostic. The 0.620 campaign target requires a separately trained model on the exact RICO 5K split and evaluator; this phase cannot satisfy it. Previously observed native TxPert checkpoint scores 0.595494/0.596523 remain unreconciled with AdaPert's 0.580 TxPert baseline, not a confirmed match to that table.

## Implemented full AdaPert predictor

Paper: arXiv:2602.18885v2, sections 3.3–3.4 and Appendix B.3. Structural encoder: four GATv2 skip-cat layers, using the released TxPert implementation. Input graph: STRING v11.5, measured output genes with STRING coverage, top 20 incoming edges; graph coverage/counts are recorded. Learned node embeddings implement trainable projections of one-hot node identities. Semantic query: published GenePT/ada-002 gene-description vectors. The semantic and structural projections feed the additive-concatenation-equivalent nonlinear node scorer (Eq. 10). Categorical Gumbel probabilities are normalized over nodes (Eq. 12), thresholded and binary sum-pooled (Eq. 13). A trainable control encoder feeds a trainable decoder concatenating basal state, sparse context and projected gene semantics. The decoder predicts all 5,000 expression genes, not coefficients or donor mixtures.

Loss: all-gene MSE + 0.01 non-DEG Huber sum + 0.1 squared normalized-vector response alignment. The signed response projection is trainable. Single-cell expression targets are retained; alignment receives that cell's signed response masked by its perturbation's train-only DEG set. There is no frozen MIL teacher, response donor memory, Family64 or frozen decoder.

## Disclosed reconstruction choices, not recovered author settings

An official AdaPert implementation or trained checkpoint was not located in the inspected primary paper/resources. The exact text embedding version, hidden dimensions, selection threshold, temperature, hard-threshold derivative, alignment multiplier, optimizer and training schedule are not fully specified there. They are not invented as author settings.

* GAT hidden size 128/two heads, output 64, basal hidden 512, dropout .2 and BatchNorm follow the released TxPert GAT architecture. AdaPert decoder hidden size is 512.
* Primary selector temperature is 1; threshold is 1 / number of structural graph nodes. Training adds Gumbel noise; inference uses noise-free categorical probabilities. The binary forward threshold is unchanged. Its explicitly chosen straight-through derivative is sigmoid((log probability - log threshold)/.5). Empty selected sets stay empty; their frequency and selection cardinality are logged. No fallback or count rescaling is hidden.
* DEG definition follows the v2 appendix's FDR<.05 and |LFC|>.25, rather than the main text's unadjusted p<.05. Welch tests against pooled FIT control cells are an explicit choice. LFC uses inverse transformed group means, matching a common log-normalized expression approximation, not an unobserved raw-count test. The Huber transition is pooled FIT non-DEG cell-residual standard deviation.
* MSE is averaged across cells and genes; non-DEG Huber is summed across genes and averaged across cells. Alignment multiplier .1 is declared. Textual mean-MSE convention is chosen over interpreting Eq. 15 as an unnormalized gene sum.
* Public GenePT ada-002 vectors substitute for unreleased AdaPert-specific generated descriptions/embedding settings. Missing query vectors are zero and listed; no query is silently excluded. No paid language-model requests are made.
* AdamW .001, weight decay 0, batch 64, no scheduler, up to 60 full cell epochs are declared training settings. The public TxPert YAML is inference configuration, not a complete training recipe. Its architecture is reused directly; no claim of exact from-scratch author training reproduction is made.

## TxPert and fusion boundaries

TxPert uses the released full GAT architecture/configuration with its original graph universe, control encoder and expression decoder, initialized from scratch. Its single-perturbation embedding sum is vectorized and checked against the native forward in eval mode. The numeric -1 control sentinel is retained. The native checkpoint is not used to initialize training.

Fusion is a separate extension: the same AdaPert selector, decoder and losses, but STRING and GO have separate GAT channels fused with learned nodewise channel attention. It is not the published TxPert Exphormer-MG system. Its input graph universe is the AdaPert measured-gene universe, to isolate the extension within that system.

## Budget, selection and persistence

Each stage has 60 requested epochs and at most 6,600 seconds. The chain has at most 20,400 seconds plus bootstrap overhead; interruption/time limits are recorded as incomplete or budget-limited, never as faithful converged reproductions. Every epoch writes model/optimizer/Python/NumPy/Torch/CUDA RNG state, raw loss values, sparse selection counts and validation gene PD. Best checkpoint is selected only by validation batch-matched gene PD; test labels are scored after selection. Native test is already developmental. Batch-matched and global-control PD are separately named. No score is relabeled as RICO, and no production weights are overwritten.

Focused checks cover binary pooling, selector gradients, deterministic inference, explicit empty-context behavior, perturbation-disjoint train/validation/test, 16 exact cached-control comparisons per split, and the TxPert forward shortcut. GPU memory and training throughput are observed during execution. Expensive graph-gradient decomposition is not part of this training campaign.
