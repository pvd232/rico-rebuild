# GRN evidence sources, derived views, and proposed recovery

Date: 2026-09-25. This is source inspection and a proposed research direction, not a new trained candidate or production change.

## What the current names denote

`src/rico/stages/priors/graph_diffusion.py` at source commit `8b9024ebaac9efd3ce51e19309477787c673e02c` supports `grn_source` values `joung`, `curated`, and `union`. The accepted producer `01M38PBZAZKWN4AFJKSTCRA9BX` selected `joung`; it did not fuse the separately curated source. The source, sink, and ripple arrays are three computed views of the selected regulatory evidence, the spectral-PPI Gram matrix, and gene-family restarts. They are not three independent experimental GRNs.

- `grn_ppr_src`: forward random-walk/PPR representation, intended to represent downstream context.
- `grn_ppr_snk`: PPR after reversing the regulatory adjacency, with a separately constructed reverse-direction restart. It represents upstream context, not a second biological experiment, and is not simply the transpose of the forward PPR after normalization.
- `grn_ripple`: finite damped walk powers after symmetrizing the mixed graph, followed by compression. It is a local undirected context descriptor, not a directional causal-response map. The default is four hops and damping 0.5.

The compact asymmetric baseline's four priors in `asymmetric_family64_oof.NAMES` are gene_family, ppi_spectral, grn_ppr_src, and corum. Availability of sink and ripple artifacts does not mean that this baseline consumes them.

## Joung input construction actually implemented

The recorded input is `GSE217460_210322_TFAtlas_differentiated.h5ad`, decompressed SHA-256 `fba1a07c2d0e13f062737e1dfcec389c85b4cbb73cbbf1aa2b782078da1516ac`. Its source has native Viper provenance in producer `01M2QHTB9K0E9JGBWYH96MKX9A`. The implemented extraction groups cells by normalized `TF`, uses GFP/MCHERRY controls, requires at least 20 cells, computes the difference of per-group and control means in the supplied expression representation, and assigns +1 or -1 when the absolute difference is at least 0.25. Both axes are filtered to the gene catalog. This threshold is not a p-value or an estimated confidence score. The diffusion stage subsequently takes the absolute value, discarding that sign before propagation.

Joung et al., Cell 2023, DOI 10.1016/j.cell.2022.11.026, describes an H1 human embryonic stem-cell TF overexpression atlas collected after seven days. Its limitations explicitly distinguish these late transcriptional responses from immediate direct TF targets. The authors also construct co-functional TF modules from response programs. Consequently, using the existing extracted delta/sign table as direct K562 regulatory edges is an additional modeling assumption, not a property certified by that paper.

## The recovered K562-named curated GRN is not K562-specific experimental evidence

Live cloud source inspection in Actions run `36106471290` checked the successful native run `01M3803JSVDNGY6NJR97NR0CWS`, stage `build_fusion_donor_faithful_mixed_grn`. Its only inputs are `dorothea` and `collectri`; the resolved-stage SHA-256 is `420ba00ad934b61bd344fd068034d4a15867f1defd056b5b2e3a1e4d5bcfbb3a`. Its source-level outputs contain 86,501 unsigned and 30,927 signed edges before gene-catalog filtering. The source stage does not use K562 expression, chromatin accessibility, ChIP-seq, or K562 perturbation-response data. K562 in this experiment's name denotes the intended downstream task, not the experimental origin of those edges. This conclusion is about this identified producer, not a claim that no other K562 network exists anywhere.

The pinned curated-selection code combines all retained DoRothEA edges and signed CollecTRI edges for its unsigned graph. Its signed graph uses DoRothEA A/B and CollecTRI edges satisfying the implemented multiple-resource sign rule. Those resource counts should not be treated as counts of independent experiments: provider collections may share original references. The downstream curated adjacency builder assigns binary +1 regardless of stored regulatory sign, so preserving signed source evidence requires a distinct representation path.

## Measured artifact status

The source-path audit already reproduced the accepted forward artifact exactly and established that 2,054 of 2,057 uncompressed PPR rows equal alpha times their restart rows. See `prior_root_cause_audit_results.md` for the centered-Gram and normalization defects.

Additional direct inspection of the checksum-verified NPZ files from recovery artifact `10847771451` found:

| Artifact | Shape | Nonzero entries | True coverage-mask rows | SHA-256 |
|---|---:|---:|---:|---|
| joung_tfatlas | 2057 x 2057 | 3005 | 36 | c1bfa7e97b2237957434e1fa74eb0ae51eaac300662d7da44d23bb6e40e78388 |
| grn_ppr_src | 2057 x 256 | 526592 | 2057 | 7f10b8ee8fe04e11044db332812dacf81f27789ad6bb1076aa3b97cac9ecb65c |
| grn_ppr_snk | 2057 x 256 | 526592 | 2057 | ad63f32db0544d58d7545bcf8be4e2c9418dfc00c15bbc959852ed792eca2d59 |
| grn_ripple | 2057 x 256 | 0 | 0 | ea9e62fe7cea347a68002febbf343c743c45b71545038969c90d1624f49e92d7 |

The ripple artifact is entirely zero. Nonzero source or sink embeddings do not establish nontrivial graph propagation: the restart may create nonzero rows. The sink's separate diffusion contribution has not been quantified in this inspection; no claim that it is entirely zero is made. These are array-content checks, not new HOLD evaluations.

## Recommended recovery, not yet executed

1. Keep the original model and a restart-only control as references. A broken diffusion can still supply a predictive functional-restart descriptor; removing it may change useful non-regulatory information.
2. Separate the mathematical repair from source redesign. Use actual nonnegative PPI edges instead of a centered spectral Gram matrix, divide by actual positive row sums, specify dangling-row behavior, and assert nonnegativity and unit row mass for a stochastic walk. Preserve source identities and signed evidence separately; do not use negative values as transition probabilities. Confirm each operator before compression.
3. Represent curated regulatory evidence and Joung response signatures as different channels. Do not take a blind union that calls seven-day differentiation effects direct K562 regulation. Initially a non-propagated Joung response/program descriptor is a clearer use of the evidence; allow FIT-trained regularization to learn its usefulness.
4. Create actual K562 context using independently sourced K562 accessibility and TF-binding evidence, with promoter/enhancer-to-gene links. An expressed TF is not by itself evidence that all its generic targets are active. CellOracle and SCENIC+ provide precedents for contextualizing candidate regulatory structure with chromatin and expression. ABC provides a separate supported component for enhancer-to-gene mapping, including published K562 maps.
5. Retain broader TF and measured-target axes before extracting the perturbation rows. Not all perturbation targets are TFs; missing outgoing direct-regulation evidence is not automatically a defect. Physical/signaling connections and functional-similarity fallbacks should retain their own meanings rather than manufacture TF-target claims.
6. Compare evidence sources under the same downstream ridge/Hopfield and fixed response basis. Separate restart-only, repaired same-source diffusion, curated regulation, and the incremental Joung contribution. Report canonical and paired-seed HOLD PD for every completed trained arm, while selecting configurations on TUNE.

The recommended combination is a K562-contextualized regulatory prior, separately weighted Joung perturbation-response evidence, and separately typed physical-interaction context. The cited literature supports these distinctions and construction principles; it does not establish that this combination improves the RICO benchmark.

## Primary literature supporting the design distinctions

- Joung et al. (2023), A transcription factor atlas of directed differentiation. Cell. DOI: 10.1016/j.cell.2022.11.026.
- Garcia-Alonso et al. (2019), Benchmark and integration of resources for the estimation of human transcription factor activities. Genome Research. DOI: 10.1101/gr.240663.118.
- Mueller-Dott et al. (2023), Expanding the coverage of regulons from high-confidence prior knowledge for accurate estimation of transcription factor activities. Nucleic Acids Research. DOI: 10.1093/nar/gkad841.
- Kamimoto et al. (2023), Dissecting cell identity via network inference and in silico gene perturbation. Nature. DOI: 10.1038/s41586-022-05688-9.
- Bravo Gonzalez-Blas et al. (2023), SCENIC+: single-cell multiomic inference of enhancers and gene regulatory networks. Nature Methods. DOI: 10.1038/s41592-023-01938-4.
- Fulco et al. (2019), Activity-by-contact model of enhancer-promoter regulation from thousands of CRISPR perturbations. Nature Genetics. DOI: 10.1038/s41588-019-0538-0.
