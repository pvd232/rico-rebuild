The earlier conclusion that the unified biological representation simply failed was inadequate. This audit found a causally verified input-support defect in the raw-prior MLP, a degenerate direct query term in relation fusion, and material departures from the canonical graph architectures. The remaining failures differ by arm and must not be assigned one explanation.

**A preprocessing defect explains most of the raw-prior loss**

The 8,810-column gene-family block contains 2,051 columns that are zero for every FIT perturbation. Nevertheless, 261 of 357 TUNE genes and 200 of 273 HOLD genes activate at least one of those columns. The normalizer divided by a 1%-of-block-RMS standard-deviation floor, so an unseen binary value of one became 1,948.929. Normalized row RMS averaged 0.8005 on FIT, 26.2199 on TUNE and 23.5768 on HOLD. For the median HOLD row, unsupported columns account for 99.923% of the gene-family block's squared norm. CORUM contains six analogous unsupported columns, scaled to 871.110.

The old ridge descriptor uses the same floor, but ridge assigns exactly zero weights to a column that is always zero in training. A randomly initialized MLP leaves those weights random because they receive no data gradient. This made enormous, untrained contributions at inference. It is an implementation defect in adapting the prior preprocessing to a neural encoder, not evidence that the underlying annotations lack signal.

We tested a narrow causal intervention using the existing nine raw-prior checkpoints: zero only the normalized gene-family/CORUM coordinates that are zero throughout FIT. No optimizer step was taken. All FIT inputs, identity vectors, student queries and self-excluded coefficient predictions were unchanged exactly. Original coefficient predictions replayed exactly. The 73 unaffected HOLD rows had exactly zero score change.

| Saved epoch | Original TUNE | Corrected TUNE | Original HOLD | Corrected HOLD | Paired HOLD gain |
|---|---:|---:|---:|---:|---:|
| 8 | 0.303989 | **0.335563** | 0.494579 | **0.551124** | +0.056545 |
| 16 | 0.301660 | 0.335295 | 0.492687 | 0.554068 | +0.061381 |
| 32 | 0.299752 | 0.334201 | 0.488866 | 0.549789 | +0.060922 |

All values are means across the same three seeds. TUNE still chooses epoch 8. Its paired crossed seed/perturbation bootstrap 95% interval is [0.042305, 0.071328], and all three seed differences are positive. This correction recovers 70.6% of that arm's original deficit against aligned legacy at 0.574701, leaving a deficit of 0.023577. The canonical seed's corrected HOLD is 0.549566. Epoch 16 is shown transparently and is not selected on its higher HOLD result.

This is a post-evaluation bug diagnosis on the repeatedly observed development set, not an independent test. The intervention retains the original decoder and predicted control shift. It does not apply to the GenePT/AG arms, which do not consume the affected blocks. The full AG blocks did not show the gross FIT-to-HOLD normalization-scale explosion.

For future MLPs, unsupported-coordinate handling must be part of the saved transform and checked before training. This exact rule must not be applied blindly to graph encoders: a feature active outside FIT target nodes can still receive training supervision through messages into FIT nodes. Feature support must reflect the model's actual training computation.

**What the graph implementation actually did**

Each external modality passed through a D→128→64 MLP with GELU and LayerNorm. Concatenated modality outputs and missingness indicators were fused to 128 dimensions. Each relation then applied one head of one GATv2 layer, with a self edge. A relation gate averaged projected branch outputs, followed by a final MLP. There was no explicit skip from the pre-graph identity to the final identity. The node universe contained 2,057 target genes.

The resulting identity z entered both the student query head and the auxiliary donor cosine:

`logit(p,j) = 5*cos(student(z_p), frozen_teacher_j) + 4*cos(z_p,z_j)`.

Softmax mixed a fixed bank of 1,427 donor response coefficients. The teacher, coefficient memory, response decoder and control correction stayed fixed. Training minimized coefficient MSE + 0.2 coefficient correlation loss + teacher cosine loss. The two similarity terms shared an underlying identity but still defined two different geometries.

**The relation gate has a real conditioning defect**

The old score was `a^T LeakyReLU(concat(W h_i, W m_ir))`. Because the activation is coordinatewise, this separates into `u(h_i)+v(m_ir)`. The shared `u(h_i)` cancels in softmax over r. Thus the direct self/query branch cannot influence relative relation preferences; its score-weight block receives zero gradient in exact arithmetic. Channels can still depend on the node indirectly through the relation messages.

Both the supplied TxPert GAT-Hybrid equation and the official hybrid wrapper have this cancellation. Reproducing it faithfully does not justify claiming a functioning direct query-conditioned gate. The repair mixes the vectors before applying the nonlinearity: `v^T LeakyReLU(W h_i + W m_ir)`. Sharing W preserves the old projection and avoids adding capacity. The old message-half score initializes v; every other initial parameter and the random-number state remain identical. The correction removes 128 dead parameters.

A deterministic numerical check changed only the query while holding relation messages fixed: channel probabilities changed by 0.76159, with a nonzero query gradient of 0.083995. The dedicated three-seed experiment changes only this gate, reuses the old heterogeneous model as its control, and selects the repaired epoch using TUNE. The completed result below measures its performance effect separately from its mathematical correctness.

**Measured graph behavior exposes another confound**

At the original heterogeneous model's selected epoch, HOLD uses 4.894 effective channels out of five. Mean channel weights are approximately 0.199 PPI, 0.200 GRN, 0.203 reverse GRN, 0.192 GO and 0.207 DepMap. It is close to an equal mixture.

The GRN branch puts 92.9% of attention on self edges; the reverse GRN puts 99.3% on self edges. Those branches collectively receive about 40% of the fusion weight. Their presence adds self-feature transformations and model capacity, so the heterogeneous gain cannot be attributed specifically to regulatory information.

PPI propagation is broad. On HOLD, PPI-only has 55.96 effective neighbors and 6.35% self attention; PPI within the heterogeneous model has 81.76 effective neighbors and 2.50% self attention. The graph is averaging many nodes while providing no guaranteed skip path for the original identity. The pre/post-graph stable rank decreases from 10.23 to 7.16 in the heterogeneous model and from 7.57 to 5.59 in PPI-only. This is information mixing, but not evidence of constant-vector collapse.

**The remaining statistical failure is poor transfer and donor selection**

| Selected arm | FIT coefficient correlation | FIT teacher cosine | HOLD Pearson Delta |
|---|---:|---:|---:|
| Aligned legacy | 0.68455 | 0.83972 | **0.57470** |
| Raw-prior MLP, original | 0.73635 | 0.85834 | 0.49458 |
| Raw-prior MLP, support corrected | 0.73635 | 0.85834 | **0.55112** |
| GenePT heterogeneous graph | 0.72763 | 0.84050 | 0.52287 |
| Full AG MLP | 0.65312 | 0.67925 | 0.30942 |

FIT correlations in this table use self-excluded donor predictions in coefficient space; HOLD uses gene-space Pearson Delta. The two metrics are not subtracted as a train-test gap.

The heterogeneous model fits the coefficient targets better than legacy and aligns with the teacher equally well, yet generalizes worse. Its HOLD identity variance is 0.990 times FIT variance, query variance is 1.034 times FIT variance, and mean pairwise identity cosine is 0.038. It retains varied embeddings. Its top selected donor has mean observed gene-response correlation 0.3520 versus 0.4156 for legacy. This points to less useful unseen-perturbation neighborhoods, not inability to minimize the training objective or universal embedding collapse.

AG-only MLP is worse than a uniform average of donor coefficients plus the same predicted control shift: 0.30942 versus 0.37026 HOLD. The paired difference is -0.06084, interval [-0.07884, -0.04146]. Removing the auxiliary identity score improves it to 0.35041, still below that uniform reference. On HOLD, the identity-score/donor-response association is -0.0468 and query-score/donor-response association is -0.1487; legacy gives +0.2881 and +0.2295. These are descriptive correlations with observed global gene responses, not the exact coefficient-space training objective.

AG-MLP prediction variance across perturbations is only 5.9% of observed truth variance, versus 25.6% for legacy. It produces both inappropriate donor choices and compressed response variation. Pearson correlation is unchanged by positive uniform scaling of a row, so reduced amplitude alone is not an explanation for the score loss. Its FIT loss improves strongly while TUNE remains poor. This supports poor generalization in the current dense full-track adapter without dropout; it does not establish that AlphaGenome lacks useful information.

Keeping nominal score weights fixed did not keep their relative contributions fixed. Legacy identity/query logit standard deviations on HOLD are 0.655/0.972; AG-PPI gives 1.558/1.139. The learned identity term has a different scale and correlation structure. Inference-only removal of that term does not rescue the stronger graph models, so a scalar recalibration alone is not established as the remedy.

The loss-gradient audit used one fixed 128-row FIT batch. Identity-gradient norms were 4.8–7.1 times response-gradient norms, but legacy had the largest ratio. Encoder gradients were usually positively aligned or nearly orthogonal; there was no general conflict pattern sufficient to explain every failure. These local measurements do not support blaming the loss weight alone.

All four HOLD response-norm quartiles lose under the heterogeneous model, by 0.032–0.063 against legacy. The gap is not confined to weak, near-zero responses. Full and query-only saved predictions replayed with exactly zero coefficient and metric error in the diagnostic.

**The literature alignment was insufficient**

Official TxPert's shipped GAT uses four layers, two heads, a concatenated skip at every layer, 20% dropout and a top-20 incoming-neighbor graph. We used one layer, one head, no skip, no dropout and the full PPI union. Its main unseen-single model is Exphormer-MG, with multi-graph edge provenance and expander paths. That architecture was not tested.

AdaPert uses GenePT as a query for adaptive selection of structural context nodes, with selected-node aggregation and additional expression/DEG objectives. Static GenePT node features do not reproduce that mechanism. Both methods jointly learn their expression prediction systems; ours retains a frozen retrieval system. These adaptations need isolated controls before their results can support claims about the papers' mechanisms.

Two qualifications prevent overstating the mismatch. Released TxPert configurations also restrict graphs to perturbation nodes, so the smaller node universe is a departure from the user's broader-context proposal, not inherently from released TxPert. Published scores also use different splits and evaluation details; the corrective benchmark must use our exact frozen scorer and split while faithfully identifying every remaining adaptation.


**Completed gate-only correction**

The three fresh seeds completed successfully on `mantra-rico-l4-regular-2` in [GitHub Actions run 36164784678](https://github.com/pvd232/rico-rebuild/actions/runs/36164784678), source commit `ce6f29075b921b26f9b9f8d90712d43faedcd871`.

| Checkpoint | Original TUNE | Corrected TUNE | Original HOLD | Corrected HOLD | Paired HOLD gain |
|---|---:|---:|---:|---:|---:|
| 8 | 0.306752 | 0.306745 | 0.513194 | 0.513683 | +0.000489 |
| 16 | 0.309331 | 0.310144 | 0.519629 | 0.521426 | +0.001797 |
| 32, TUNE-selected | 0.309636 | **0.310354** | 0.522866 | **0.524156** | +0.001290 |

At epoch 32, mean TUNE rises by 0.000717, but only one of three paired seeds improves. The correction therefore fails the predeclared eligibility rule requiring at least two TUNE seed wins. HOLD improves in two of three seeds, with descriptive crossed 95% interval **[-0.006007, 0.009240]**. The fixed canonical seed scores 0.530405 HOLD; the three-seed mean is the primary comparison.

The trained gate now demonstrably responds to its query. Reversing query rows while holding messages fixed changes channel probabilities by up to 0.08155, mean 0.00891; the direct query gradient norm is 3.88405. Mean relation weights remain near 0.2. All 12 fresh-process prediction/identity replay errors are exactly zero.

This repairs the intended direct-conditioning mechanism, but the small, uncertain gain does not explain the roughly 0.052 HOLD deficit of the original heterogeneous graph versus legacy. The large causal recovery belongs to the separate raw-prior support correction. Neither corrected experimental model replaces the archived legacy candidate.

ViperCloud revision `fbb955692128a1ea89507ab0a82d48a2e1fd1920dd3400397b9c94131d931310` contains 65 verified files, 301,812,393 bytes, under `experiments/direct_mil_press_graph/36164784678/`. The complete result/selection/numerical-test/replay/cloud bundle is `direct_mil_relation_gate_repair_2026-09-25.json`.

**Runner routing**

The temporary queue was a routing collision on the named dedicated VM, not a shortage of GitHub-hosted GPU capacity. Both our workflow and `.github/workflows/hopfield-matched-txpert.yml` at commit `de28e4212194a8f59a81bb0f903ec899dd044837` explicitly requested `[self-hosted, linux, x64, rico-l4-regular-2]`. The other workflow occupied the same runner until our job could start. No other job was cancelled or modified; our experiment subsequently completed and published successfully.

**Decision**

The broad negative conclusion about biological identity learning is withdrawn. We have identified and corrected a raw-feature support defect with a large, isolated gain; diagnosed a direct-conditioning defect in the relation gate; and shown that the strongest remaining replacements learn FIT targets but retrieve less appropriate responses for unseen perturbations. The original graph panel did not isolate the canonical architectures well enough to reject them.

Aligned legacy remains the archived best candidate at 0.57470 mean HOLD (0.57475 fixed seed). The 0.62 target remains unmet, and this audit does not promote a new production model. A justified next graph comparison should start from the corrected feature baseline and preserve intrinsic node information, using the canonical skip-connected, regularized operator. It should separately assess the representation and the frozen retrieval objective rather than changing both implicitly.

Detailed evidence is in the companion saved-prediction, graph-attention, gradient, raw-support intervention, and literature-fidelity artifacts. The full saved-prediction JSON is also committed as gzip. All uncertainty intervals here are descriptive, use three student seeds and a fixed teacher/split, and omit model-selection uncertainty and repeated-HOLD reuse.

The raw-prior intervention is persisted under Viper revision `fb710eaafc767cb8ea48f512feba58d7db2b39ba365dabb1ac9792ec27108c3f`, prefix `experiments/direct_mil_press_graph/raw_prior_support_repair_20260925/`. All 33 files (122,891,630 bytes), including corrected predictions and saved feature-support masks, were verified. The identifier denotes a manual read-only audit, not a GitHub Actions training run.
