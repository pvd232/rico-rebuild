# Current model priors

[source_catalog.json](source_catalog.json) declares the 12 original prior
sources consumed by the final model reconstruction: HGNC, CORUM,
DoRothEA/OmniPath, CollecTRI, BioGRID, IntAct, HuRI, APID, Complex Portal and the
two ComPPI sources, plus STRING v12.0 for MIL interaction features. Each source
retains its release identity, exact download request, expected bytes and SHA-256,
current consumers and parsing owner.

Viper requires download requests and verified retrieval receipts for stages
that declare `input_roots="download"`. The catalogue is a RICO convention;
RICO's [source declarations](../../src/rico/plans/priors/sources.py) translate
its entries into Viper downloads. Saved run records establish which file a
particular model actually used.

The catalogue covers these biological priors. Atlas, GEARS, UniProt chunks,
GenePT, DepMap, process downloads and chromatin sources have separate manifests.
The [input inventory](../../docs/MODEL_INPUT_INVENTORY.md) connects all sources
to the 21 assembled inputs; the
[semantic review](../../docs/MODEL_INPUT_SEMANTICS.md) explains their meanings.

STRING replaces the provider union in MIL interaction features at 112 coordinates.
The direct-provider sources remain required by the separate control predictor.
Joung, Jensen COMPARTMENTS and MSigDB are absent from current model bindings;
their historical catalogue entries remain in Git history and run snapshots.

[uniprot_feature_sources.json](uniprot_feature_sources.json) records the exact
33 UniProt responses used to build the annotation memberships. Their hashes
define the response versions even where the provider URL has no release name.

From the repository root, `python -m pytest -q tests/test_prior_sources.py`
checks catalogue identities, schema validation and acquisition declarations.
Run it in the project's `.venv` environment. These checks declare downloads;
they do not fetch the source bodies.
