# K562 AlphaGenome acquisition — 2026-09-30

All **959 1-Mb requests completed**, covering all **7,378 regions**, including
all **1,967 regions absent from the legacy AG cache**. The bulk acquisition took
226.9 seconds after one initial request. There were no recorded request failures.
This acquired research data; it did not retrain MIL, fit normalization or change
the frozen model. The user is independently implementing the element-boundary
and fallback-promoter patch in the original worktree.

## Current metadata

| Output | K562 tracks | Native resolution |
| --- | ---: | ---: |
| ATAC | 1 | 1 bp |
| Histone ChIP | 10 | 128 bp |
| Protein-binding ChIP | 306 | 128 bp |
| Contact maps | 0 | Not acquired |

The binding metadata names 269 protein-target labels, resolving to 267 canonical
HGNC proteins, including 55 in the graph universe. POLR2AphosphoS2 and
POLR2AphosphoS5 remain explicitly unresolved rather than silently collapsing
modified targets. All 306 track labels match their legacy counterparts after
the recorded punctuation/whitespace normalization; canonical protein identities
were checked independently. This does not identify the legacy model revision.

Current labels distinguish 81 CRISPR-insertion tracks, 35 stable-expression
tracks and 190 tracks with no modification label. Stable expression by itself
does not establish a BAC method. Full labels and the API modification flag are
retained. Current metadata provides no K562 contact-map track; measured K562
ABC/Hi-C evidence remains separate.

## Files and coordinates

L4 root:
`/home/machina/rico-controlstate-stopping-experiment/direct_mil_ag_acquisition/20260930`

- `region_profiles.npz`: raw context and element arrays, each **[7378,317,16]**.
- `region_index.tsv.gz`: coordinate-to-window mapping and native-window hashes.
- `cache/windows/window_*.npz`: native-resolution crops and their coordinates.
- `K562_metadata.json`: actual channel metadata in returned order.
- `K562_binding_mapping.json`: explicit current protein and assay-context mapping.
- `AG_acquisition_plan.json`, `regions.tsv.gz`, `hg38.chrom.sizes`: request inputs.
- `acquisition_summary.json`, `cache/contract.json`, `cache/progress.json`: receipts.

Each region retains a 2-kb context and its actual annotated element interval.
Native crops cover their union, including intersecting boundary bins. Sixteen-bin
views use genomic-overlap-weighted means of native values in original API units.
For ChIP, values within a native 128-bp bin are treated as constant; the pooled
views do not create finer binding localization. Full native crops allow the
boundary patch to choose its own pooling without another API call.

Join a rebuilt region table by **chromosome, element start, element end**, not
by old region row numbers. Removing fallback promoters changes row numbering.

```python
with np.load(root / "region_profiles.npz") as cache:
    coordinate_to_row = {
        (str(chrom), int(start), int(end)): i
        for i, (chrom, (start, end)) in enumerate(
            zip(cache["chromosomes"], cache["element_bounds"])
        )
    }
    i = coordinate_to_row[(chromosome, element_start, element_end)]
    context = cache["raw_context_profiles"][i]  # [317,16]
    element = cache["raw_element_profiles"][i]  # [317,16]
```

Raw ChIP values can be large: observed maxima were 15,488 for histone and 80,896
for binding; ATAC maximum was 90.5. These are raw track units, not normalized
MIL features. No gradient conclusions follow from acquisition magnitudes.
FIT-only preprocessing must be fitted on the chosen rebuilt region population
before any permitted model experiment. The old normalizer must not be assumed
appropriate for the new 1-Mb-context predictions.

## Provenance and use

- SDK: **alphagenome 0.9.0**, isolated from the training environment; package
  release hashes and installation receipt retained.
- API model selector: **ALL_FOLDS**, one explicit model choice per request.
- Assembly: **GRCh38**; ontology: **EFO:0002067**.
- The service does not expose an immutable model-weight hash here. The selector,
  SDK, metadata, request coordinates, acquisition date and returned artifact
  hashes are recorded. Cache replay does not depend on future API behavior.
- Consolidated file SHA256:
  `7c1b0d232fa92c8212f42785e5303c74a2ac849f13f1be69d6196fd307b4f8bf`.
- Metadata SHA256:
  `2d57c16783e68e9332a4cbc28e9daeb16dab0763940a3ba825ec4d351eeead76`.
- Acquisition code: `dd1e277`; consolidation and archival code:
  `eb7ce5ecbb0762b70f0f8dae2b31553866b85bb1`.

**Use condition to resolve:** the current official
[AlphaGenome API FAQ](https://www.alphagenomedocs.com/faqs.html#other) states that
API outputs should not be used to train other machine-learning models. This
acquisition does not establish permission to incorporate the cache into MIL
training or production. Resolve the applicable terms/authorized route first.

The builder correction can be evaluated separately from changing to this fresh
cache. The new model selector and 1-Mb sequence context are additional factors;
do not attribute their combined effect solely to corrected element boundaries.

The accompanying `cloud_results.ref.json` records Viper archival. No independent
remote readback or MIL checkpoint replay was performed. Credentials are stored
outside the repository and acquisition directory and are not archived.

Viper snapshot: `cc3f1b434709e67f2221269852eadc56391756ca5c348c2ce83acd57b3f3d8f6` (1,933 files; 424,163,513 bytes).
