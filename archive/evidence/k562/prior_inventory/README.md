# K562 prior inventory evidence

These files are exact copies of the retained provenance records at legacy MANTRA
commit `6bedf04247d76738ff57ff51153166bde9757c10`.

- `source_sets/` contains one declared source set for each of the 24 prior
  packages consumed by the retained model stack.
- `parity_reports/` contains the 18 retained package build reports that reach a
  comparable output. A missing report remains an explicit `not_replayed` state.
- `compressed_manifest.json` describes the 11 arrays in the retained compressed
  prior bundle.
- `family64_build_config.yaml` and `family64_source_paths.yaml` define the exact
  source order and regulatory inputs used to build the shared Hopfield/MIL
  `family64` input.

VIPER hashes these files as inputs to the `k562_prior_inventory` experiment. The
generated inventory records unresolved sources and nonmatching reconstructions;
it does not promote those records into successful parity claims.
