# STRING and interaction width

Three direct MIL ablations change the interaction prior, its PCA width, or both.
All use seed **123464**, the repaired control predictor and the **all-treated OT**
baseline. Main Family64, control PPI128/CORUM128, cluster labels, response frames,
cell pool, other biological priors, split, training recipe and scoring truth stay
fixed. Hopfield does not consume this interaction representation and was unchanged.

| Interaction prior | Coordinates | TUNE | HOLD | Change from baseline | Selected / completed passes |
|---|---:|---:|---:|---:|---:|
| Current providers; adopted baseline | 112 | 0.6628857894 | 0.6243932867 | — | 6 / 8 |
| STRING | 112 | 0.6628920556 | 0.6245666906 | +0.0001734039 | 6 / 7 |
| Current providers | 128 | 0.6605306136 | 0.6208240664 | -0.0035692203 | 4 / 7 |
| STRING | 128 | 0.6635172811 | 0.6245852564 | +0.0001919697 | 6 / 9 |

STRING112 improves HOLD by 0.0001734039 over the repaired baseline. STRING128
adds only 0.0000185658 over STRING112. Increasing the current-provider representation
to 128 lowers HOLD by 0.0035692203. These are single-seed development comparisons;
they do not establish a reliable advantage across seeds. Retain 112 coordinates
unless another requirement justifies the extra width. The user adopted STRING112;
the [MIL pointer](../../models/direct_mil.json) and [benchmark index](../../benchmarks/current.json)
now select the independently confirmed native checkpoint for that configuration.
The [Viper benchmark](../../docs/STRING112_CERTIFICATION.md) records its scores
and confirmation. The direct checkpoint measured here is
[archived](../../models/archive/direct_mil_string112_direct_20261006.json).

## Source and transformation

The human **STRING v12.0 functional combined-score network** replaces the existing
provider union. The downloaded links and aliases match the SHA-256 hashes in the
[original source inventory](../../archive/evidence/k562/prior_inventory/source_sets/go_localized_string.json).
Exact HGNC IDs, Ensembl gene IDs and HGNC-approved symbols join proteins to the
existing gene catalog. Conflicting protein mappings are excluded. Edges retain
combined scores **≥700**, use score/1,000 as their weight, omit self edges and
collapse duplicate gene pairs by maximum confidence. The resulting undirected
graph contains **43,135 gene pairs**. It then uses the existing row normalization,
FIT column standardization and FIT-only randomized PCA.

The replacement changes both interaction features for donor retrieval and the
cosine top-four interaction neighbors in MIL's graph. It leaves the separate
control predictor's PPI128 and CORUM128 inputs fixed.

| Population | Genes | Mapped to STRING | With an edge at ≥700 |
|---|---:|---:|---:|
| FIT | 1703 | 1702 | 1535 |
| TUNE | 82 | 82 | 80 |
| HOLD | 272 | 272 | 267 |

The [coverage record](graph/string.json) lists every unmapped or isolated gene.
STRING supplies integrated, calibrated functional associations from experimental,
curated, co-expression, literature and evolutionary evidence. Its scores measure
association confidence. The direct-provider union instead preserves six provider
blocks, availability and degree features, and ComPPI localization features.
Replacing it loses those separate features and raw-record detail. STRING overlaps
several of the providers, so appending both representations would duplicate some
evidence. [STRING score definitions](https://string-db.org/help/scores/).

## Records

[Results](results.json), [settings](settings.json), [source inputs](sources.json),
[artifact index](artifact_index.json), [runtime](runtime.json),
[control-target baseline](../control_target_repair_20261006/README.md).
Each trial retains its selected checkpoint, TUNE/HOLD predictions and training
record. Local copies retain checkpoints and predictions; full input tensors and
raw downloads remain on the L4 persistent disk at
`/home/machina/rico-treated-qc-20261006/experiments/string_interactions_20261006/`.

No Viper execution or independent checkpoint replay was performed. Each completed
measurement was saved before the next trial. The first graph-report attempt used
approved symbols without resolving an older split alias; the repaired join
includes catalog aliases. No model forward passes were repeated for that repair.
