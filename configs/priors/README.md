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

## Refresh public inputs on the GPU

From the repository root, run `python -m rico.commands.download_sources` in
the locked environment. Pass individual source names to retry failed transfers.
For example, `python -m rico.commands.download_sources intact complex_portal`
retries the two EBI files. Each successful run prints its VIPER reference.

The command uses publisher URLs only. It keeps the checksums for fixed
releases. A live database query gets a new receipt even if it returns
different annotations for the same accessions. Compare the live HGNC
accession set with the UniProt rows before using them in a model. The
historical replay retains its existing pins.

The TxPert request reads the compressed split member from Zenodo. The IntAct
ZIP includes positive and negative interactions. Only `intact-micluster.txt`
corresponds to the positive interaction file used by the model. Reactome's
human BioPAX file supplies the transcript IDs for a separate Ensembl lookup.
To retry only that lookup, pass `--reactome-run` and the resolved run path.

The four AlphaGenome files are derived predictions and supporting metadata.
Recreating them requires a separate model run. This command leaves them
out and never falls back to an earlier workspace.
