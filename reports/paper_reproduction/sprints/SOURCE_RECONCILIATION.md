# AdaPert source reconciliation — 2026-09-26

This audit does not modify the attached v1 reproduction or claim the paper is invalid. It separates literal equations, later source evidence, and unrecovered executable choices. The attached v1 remains the original source; later v2 information is outside context used to check implementation fidelity.

## A normalization axis that cannot be silently guessed

Attached v1 page5 equations11–12 normalize one categorical distribution over all graph nodes; equation13 sums embeddings of nodes whose probability exceeds T. For nonnegative probabilities summing to1, k selected nodes obey k*T<1 under strict >. Thus T=0.1 permits at most9 selected nodes; T=0.05 at most19. This is an arithmetic bound independent of learning, graph size, temperature, or how many Gumbel samples are averaged.

The official v2 Figure24 image is titled “POLR2B — Layer3 Attention Filtering vs. DEGs”. Its T=0.10 bars contain38/42/182/233 nodes across1/2/3/4-hop sets; T=0.05 contains66/713/4323/3781. These cannot be counts from one globally normalized categorical distribution thresholded at those T values. The nearby caption describes attention scores, but the layer-specific title leaves open whether this figure concerns local GAT edge attention rather than the equation12 context selector. That is an unresolved distinction, NOT proof of a particular replacement operator. Per-neighborhood attention, independent inclusion gates, or a separately rescaled score can allow the counts; which the authors used is unestablished.

Sources inspected: https://arxiv.org/html/2602.18885v2 (AppendixE, Figure24) and the actual rendered image https://arxiv.org/html/2602.18885v2/figures/kg_threshold_polr2b.png . The image's 1-hop T=.10 count is38; the prose's2 refers to a different threshold in the image and must not be copied as a verified T=.10 count.

## Graph universe and decoder inputs

The attached v1 Table6 has4509HVG nodes/89793top20 edges, which our v1 inputs match. Later v2 Figure20 displays18.2K STRING nodes/171K edges at0.6188PD, and Figure22's caption explicitly says all standard STRING variants use18.2K nodes. A match to the4509-node table therefore does not establish a match to the later high-scoring experimental configuration. It remains unclear which graph variant produced every reported score.

The v2 AppendixB.3 explicitly concatenates basal state, context and the gene semantic embedding at the decoder. The v1 equation3/Figure2 show basal and perturbation/context states, without fully specifying the latter's composition. Removing the semantic decoder path was our interpretation, not a recovered author-code correction. No unpublished architecture should be inferred solely from that omission.

Sources: v2 AppendixB.3 and AppendixE; actual graph image https://arxiv.org/html/2602.18885v2/figures/kg_graph_source_with_coexpress.png . No official AdaPert implementation link was established in the current arXiv abstract/HTML searches. This is a scoped unsuccessful lookup, not a universal assertion that no code exists.

## Loss and reproduction boundary

The v1 reconstruction prose says mean squared error while equation15 shows a squared vector norm; auxiliary loss reductions/multipliers and selection backward/inference policies are not completely recovered. The paired reduction sprint is an explicit test of that ambiguity, not an author-setting claim. A low score in a guessed configuration is not evidence against the published method. Equally, a future high score from a different gate, graph, or decoder must be labelled an operational reconstruction/variant, not an exact numerical reproduction.

No TEST labels, parameter changes, or additional GPU runs were used for this source audit. The sources support investigating normalization axis and graph scope before launching further long fits. They do not support silently replacing equation12 with Bernoulli sampling and calling it faithful.


## Newly recovered author rebuttal (more specific than the published equations)

Repository qkrdmsghk/rebuttal, commit9a258f83a3a5c11a2cb9742b1bb025e2df4a346d, index.html lines228/760 explicitly names GenePertESM and **attention-weighted sum pooling**. Lines768 describes **nn.Embedding + Linear(3072→128) of GenePertESM at every forward**, not merely LLM initialization and not structural one-hot-only embeddings. It reports9854/18216nodes having semantic vectors. The exact availability/alias mapping is not supplied, so our reconstruction restricts semantic injection to exact-symbol GEARS-axis matches and reports actual count.

The author-associated PertVCFM datamodule maps GenePertESM to GenePT_emebdding_v2/GenePT_gene_protein_embedding_model_3_text.pickle. (the terminal period is part of the actual member name). This is a text embedding from gene/protein descriptions, not a protein-sequence ESM model. Its public TxPert implementation concatenates the raw p_emb vector at the decoder. It remains a related implementation, not established as the AdaPert code.

These are substantive omissions in our previous attempts: no continuous node-semantic injection, the wrong semantic dimensionality/description variant, and binary rather than attention-weighted context pooling. They justify a source-explicit fromscratch reconstruction before more repairs of the old collapsed checkpoint. The rebuttal still does not specify the actual selector normalization/backward/inference policy or all loss reductions; those choices must remain labelled.

Author source https://github.com/qkrdmsghk/rebuttal/blob/9a258f83a3a5c11a2cb9742b1bb025e2df4a346d/index.html ; mapping https://github.com/qkrdmsghk/PertVCFM/blob/0b5625a84b0c99cb9df958ecd4e009870dc52df1/PoC_model/gspp/data/datamodule.py ; decoder https://github.com/qkrdmsghk/PertVCFM/blob/0b5625a84b0c99cb9df958ecd4e009870dc52df1/PoC_model/gspp/models/txpert.py . OpenReview access encountered a403challenge; no challenge was bypassed and its unseen contents are not evidence.
